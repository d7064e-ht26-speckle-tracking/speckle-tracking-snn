"""Tests of the loss and training loop in training.py, on made-up windows.

The windows hold frames of random event counts and a made-up displacement label,
a sine wave over the window's time steps, so the tests run without recordings.
"""

import math

import pytest
import torch

from speckle_tracking.models import ConvSNN
from speckle_tracking.training import (
    displacement_loss,
    predict,
    scored_steps,
    train_epoch,
)

SEED = 0
FRAME_SHAPE = (2, 12, 16)  # channels, rows, columns
WINDOWS = 4
STEPS = 20
WARMUP_STEPS = 5
EVENTS_PER_BLOCK = 2.0  # the mean event count per block and time step
LABEL_AMPLITUDE_MM = 0.1  # mm
LABEL_CYCLES = 1.5  # sine-wave cycles of the label per window
LEARNING_RATE = 1e-2
PASSES = 30


def _windows() -> tuple[torch.Tensor, torch.Tensor]:
    """Return made-up frames and displacement labels of WINDOWS windows.

    The frames have shape (WINDOWS, STEPS, *FRAME_SHAPE), with Poisson-distributed
    counts fixed by the seed. The labels have shape (WINDOWS, STEPS), in mm: each
    window's label is the same sine wave, started at a phase of its own.
    """
    torch.manual_seed(SEED)
    mean_counts = torch.full((WINDOWS, STEPS, *FRAME_SHAPE), EVENTS_PER_BLOCK)
    frames = torch.poisson(mean_counts)

    steps = torch.arange(STEPS)
    start_phases = torch.arange(WINDOWS)[:, None]  # rad
    angles = 2 * math.pi * LABEL_CYCLES * steps / STEPS + start_phases
    displacement = LABEL_AMPLITUDE_MM * torch.sin(angles)  # mm
    return frames, displacement


def _model() -> ConvSNN:
    """Return an untrained ConvSNN whose weights are fixed by the seed."""
    torch.manual_seed(SEED)
    return ConvSNN(
        FRAME_SHAPE,
        beta=0.9,
        output_beta=0.9,
        conv_channels=(8, 16),
        recurrent=False,
    )


def _weights(model: ConvSNN) -> list[torch.Tensor]:
    """Return copies of the model's parameters, unaffected by later updates."""
    return [parameter.detach().clone() for parameter in model.parameters()]


def test_displacement_loss_is_the_mean_squared_error_after_the_warmup() -> None:
    """The loss equals the mean squared error over the steps after the warm-up."""
    _, target = _windows()
    predicted = torch.zeros_like(target)
    after_warmup = slice(WARMUP_STEPS, None)

    loss = displacement_loss(predicted, target, WARMUP_STEPS)

    by_hand = ((predicted[:, after_warmup] - target[:, after_warmup]) ** 2).mean()
    assert torch.isclose(loss, by_hand)


def test_displacement_loss_ignores_the_warmup() -> None:
    """Changing the output during the warm-up leaves the loss unchanged."""
    _, target = _windows()
    predicted = torch.zeros_like(target)
    changed_in_warmup = predicted.clone()
    changed_in_warmup[:, :WARMUP_STEPS] += 1.0

    loss = displacement_loss(predicted, target, WARMUP_STEPS)
    changed_loss = displacement_loss(changed_in_warmup, target, WARMUP_STEPS)

    assert torch.equal(changed_loss, loss)


def test_scored_steps_are_the_real_steps_after_the_warmup() -> None:
    """A window padded after step 8 of 10, with a warm-up of 2, scores steps 2-7."""
    is_real_step = torch.tensor([[True] * 8 + [False] * 2, [True] * 10])

    scored = scored_steps(is_real_step, 2)

    assert scored[0].tolist() == [False] * 2 + [True] * 6 + [False] * 2
    assert scored[1].tolist() == [False] * 2 + [True] * 8


def test_displacement_loss_ignores_the_padding() -> None:
    """Changing the output at padded steps leaves the loss unchanged."""
    _, target = _windows()
    predicted = torch.zeros_like(target)
    is_real_step = torch.ones_like(target, dtype=torch.bool)
    is_real_step[0, -4:] = False
    changed_in_padding = predicted.clone()
    changed_in_padding[0, -4:] += 1.0

    loss = displacement_loss(predicted, target, WARMUP_STEPS, is_real_step)
    changed_loss = displacement_loss(
        changed_in_padding, target, WARMUP_STEPS, is_real_step
    )

    assert torch.equal(changed_loss, loss)


def test_train_epoch_changes_every_weight() -> None:
    """One pass reaches every layer: every parameter of the model changes."""
    frames, target = _windows()
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    weights_before = _weights(model)

    train_epoch(model, [(frames, target)], optimizer, WARMUP_STEPS)

    for before, after in zip(weights_before, model.parameters(), strict=True):
        assert not torch.equal(before, after.detach())


def test_train_epoch_lowers_the_loss_on_one_window() -> None:
    """Repeated passes over a single window lower its loss."""
    frames, target = _windows()
    one_window = [(frames[:1], target[:1])]
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    pass_losses = [
        train_epoch(model, one_window, optimizer, WARMUP_STEPS).mean_loss
        for _ in range(PASSES)
    ]

    assert pass_losses[-1] < pass_losses[0]


def test_train_epoch_gives_one_gradient_norm_per_update() -> None:
    """Two batches give two gradient norms, each above 0."""
    frames, target = _windows()
    two_batches = [(frames[:2], target[:2]), (frames[2:], target[2:])]
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    result = train_epoch(model, two_batches, optimizer, WARMUP_STEPS)

    assert len(result.gradient_norms) == 2
    assert all(norm > 0 for norm in result.gradient_norms)


def test_clipping_limits_the_update_to_the_maximum_norm() -> None:
    """With plain gradient descent at a step size of 1, the update is the gradient.

    A limit far below the gradient's norm then makes the weights move by exactly
    the limit, while the norm returned is the one before clipping.
    """
    frames, target = _windows()
    model = _model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    weights_before = _weights(model)
    max_gradient_norm = 1e-4

    result = train_epoch(
        model, [(frames, target)], optimizer, WARMUP_STEPS, max_gradient_norm
    )

    changes = [
        after.detach() - before
        for before, after in zip(weights_before, model.parameters(), strict=True)
    ]
    all_changes = torch.cat([change.flatten() for change in changes])
    change_norm = torch.linalg.vector_norm(all_changes)
    assert result.gradient_norms[0] > max_gradient_norm
    assert change_norm.item() == pytest.approx(max_gradient_norm, rel=1e-3)


def test_predict_leaves_the_weights_unchanged() -> None:
    """Running the model over the windows doesn't update it."""
    frames, _ = _windows()
    model = _model()
    weights_before = _weights(model)

    predict(model, frames, batch_size=WINDOWS)

    for before, after in zip(weights_before, model.parameters(), strict=True):
        assert torch.equal(before, after.detach())


def test_predict_gives_each_windows_output_in_order() -> None:
    """Batches of uneven size give the same output as one window at a time."""
    frames, _ = _windows()
    model = _model()

    predicted = predict(model, frames, batch_size=WINDOWS - 1)

    with torch.no_grad():
        one_at_a_time = torch.cat([model(window[None]) for window in frames])
    assert predicted.shape == (WINDOWS, STEPS)
    assert torch.allclose(predicted, one_at_a_time, atol=1e-5)

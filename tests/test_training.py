"""Tests of the loss and training loop in training.py, on made-up windows.

The windows hold frames of random event counts and a made-up displacement label,
a sine wave over the window's time steps, so the tests run without recordings.
"""

import math

import torch

from speckle_tracking.models import ConvSNN
from speckle_tracking.training import displacement_loss, train_epoch, validation_loss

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
    return ConvSNN(FRAME_SHAPE)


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
        train_epoch(model, one_window, optimizer, WARMUP_STEPS) for _ in range(PASSES)
    ]

    assert pass_losses[-1] < pass_losses[0]


def test_validation_loss_leaves_the_weights_unchanged() -> None:
    """Computing the validation loss doesn't update the model."""
    frames, target = _windows()
    model = _model()
    weights_before = _weights(model)

    validation_loss(model, [(frames, target)], WARMUP_STEPS)

    for before, after in zip(weights_before, model.parameters(), strict=True):
        assert torch.equal(before, after.detach())


def test_validation_loss_is_the_mean_over_windows() -> None:
    """Over batches of different sizes, the loss is the mean of each window's loss."""
    frames, target = _windows()
    batches = [(frames[:1], target[:1]), (frames[1:], target[1:])]
    model = _model()

    loss = validation_loss(model, batches, WARMUP_STEPS)

    with torch.no_grad():
        window_losses = [
            displacement_loss(model(frames[i : i + 1]), target[i : i + 1], WARMUP_STEPS)
            for i in range(WINDOWS)
        ]
    assert math.isclose(loss, torch.stack(window_losses).mean().item(), rel_tol=1e-5)

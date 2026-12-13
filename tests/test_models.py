"""Tests of the SNN in models.py, untrained, on frames of random event counts."""

import torch

from speckle_tracking.models import ConvSNN

SEED = 0
FRAME_SHAPE = (2, 30, 70)  # channels, rows, columns; 30 and 70 aren't multiples of 4
BATCH = 3
STEPS = 20
LAST_KEPT_STEP = 9
EVENTS_PER_BLOCK = 2.0  # the mean event count per block and time step


def _model_and_frames() -> tuple[ConvSNN, torch.Tensor]:
    """Return an untrained ConvSNN and a batch of frames of random event counts.

    The frames have shape (BATCH, STEPS, *FRAME_SHAPE), with Poisson-distributed
    counts. The seed fixes both the model's weights and the counts.
    """
    torch.manual_seed(SEED)
    model = ConvSNN(FRAME_SHAPE)
    mean_counts = torch.full((BATCH, STEPS, *FRAME_SHAPE), EVENTS_PER_BLOCK)
    frames = torch.poisson(mean_counts)
    return model, frames


def test_conv_snn_gives_one_output_per_time_step() -> None:
    """The output has one value per window and time step."""
    model, frames = _model_and_frames()

    with torch.no_grad():
        output = model(frames)

    assert output.shape == (BATCH, STEPS)


def test_conv_snn_is_causal() -> None:
    """Changing frames after a step leaves the outputs up to that step unchanged."""
    model, frames = _model_and_frames()
    changed_frames = frames.clone()
    changed_frames[:, LAST_KEPT_STEP + 1 :] += 1
    kept = slice(0, LAST_KEPT_STEP + 1)
    later = slice(LAST_KEPT_STEP + 1, None)

    with torch.no_grad():
        output = model(frames)
        changed_output = model(changed_frames)

    assert torch.equal(changed_output[:, kept], output[:, kept])
    # The change reaches the later outputs, so the check above is not empty.
    assert not torch.allclose(changed_output[:, later], output[:, later])


def test_conv_snn_starts_every_window_from_rest() -> None:
    """A window gives the same output alone as in a batch with other windows."""
    model, frames = _model_and_frames()

    with torch.no_grad():
        batch_output = model(frames)
        alone_output = model(frames[1:2])

    assert torch.allclose(alone_output[0], batch_output[1], atol=1e-6)

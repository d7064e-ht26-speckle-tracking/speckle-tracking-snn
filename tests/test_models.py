"""Tests of the SNN in models.py, untrained, on frames of random event counts."""

import pytest
import torch

from speckle_tracking.models import ConvSNN, build_model

SEED = 0
FRAME_SHAPE = (2, 30, 70)  # channels, rows, columns; 30 and 70 aren't multiples of 4
BATCH = 3
STEPS = 20
LAST_KEPT_STEP = 9
EVENTS_PER_BLOCK = 2.0  # the mean event count per block and time step
SETTINGS = {
    "name": "ConvSNN",
    "beta": 0.8,
    "output_beta": 0.95,
    "conv_channels": [4, 6],
    "recurrent": False,
}


def _model_and_frames(recurrent: bool = False) -> tuple[ConvSNN, torch.Tensor]:
    """Return an untrained ConvSNN and a batch of frames of random event counts.

    The frames have shape (BATCH, STEPS, *FRAME_SHAPE), with Poisson-distributed
    counts. The seed fixes both the model's weights and the counts.

    Parameters
    ----------
    recurrent — whether the second LIF layer receives its own spikes.
    """
    torch.manual_seed(SEED)
    model = ConvSNN(
        FRAME_SHAPE,
        beta=0.9,
        output_beta=0.9,
        conv_channels=(8, 16),
        recurrent=recurrent,
    )
    mean_counts = torch.full((BATCH, STEPS, *FRAME_SHAPE), EVENTS_PER_BLOCK)
    frames = torch.poisson(mean_counts)
    return model, frames


def test_conv_snn_gives_one_output_per_time_step() -> None:
    """The output has one value per window and time step."""
    model, frames = _model_and_frames()

    with torch.no_grad():
        output = model(frames)

    assert output.shape == (BATCH, STEPS)


@pytest.mark.parametrize("recurrent", [False, True])
def test_conv_snn_is_causal(recurrent: bool) -> None:
    """Changing frames after a step leaves the outputs up to that step unchanged."""
    model, frames = _model_and_frames(recurrent)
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


@pytest.mark.parametrize("recurrent", [False, True])
def test_conv_snn_starts_every_window_from_rest(recurrent: bool) -> None:
    """A window gives the same output alone as in a batch with other windows."""
    model, frames = _model_and_frames(recurrent)

    with torch.no_grad():
        batch_output = model(frames)
        alone_output = model(frames[1:2])

    assert torch.allclose(alone_output[0], batch_output[1], atol=1e-6)


def test_build_model_uses_the_settings() -> None:
    """The model is of the named class, with the given decay rate and channels."""
    model = build_model(SETTINGS, FRAME_SHAPE)

    assert isinstance(model, ConvSNN)
    assert model.lif1.beta.item() == pytest.approx(0.8)
    assert model.output_neuron.beta.item() == pytest.approx(0.95)
    assert (model.conv1.out_channels, model.conv2.out_channels) == (4, 6)


def test_build_model_refuses_an_unknown_model() -> None:
    """A name that isn't a model class is refused."""
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(SETTINGS | {"name": "OtherSNN"}, FRAME_SHAPE)


def test_build_model_refuses_missing_and_unknown_settings() -> None:
    """No setting gets a default value, and a misspelled one isn't ignored."""
    without_beta = {key: value for key, value in SETTINGS.items() if key != "beta"}

    with pytest.raises(TypeError, match="beta"):
        build_model(without_beta, FRAME_SHAPE)
    with pytest.raises(TypeError, match="betta"):
        build_model(SETTINGS | {"betta": 0.9}, FRAME_SHAPE)


def test_recurrent_weight_scale_scales_the_starting_recurrent_weights() -> None:
    """A scale of 0.1 gives recurrent weights and bias a tenth of the default ones."""
    settings = {"beta": 0.9, "output_beta": 0.9, "conv_channels": (8, 16)}
    torch.manual_seed(SEED)
    default = ConvSNN(FRAME_SHAPE, recurrent=True, **settings)
    torch.manual_seed(SEED)
    scaled = ConvSNN(
        FRAME_SHAPE, recurrent=True, recurrent_weight_scale=0.1, **settings
    )

    default_recurrent = default.lif2.recurrent
    scaled_recurrent = scaled.lif2.recurrent
    assert torch.allclose(scaled_recurrent.weight, 0.1 * default_recurrent.weight)
    assert torch.allclose(scaled_recurrent.bias, 0.1 * default_recurrent.bias)

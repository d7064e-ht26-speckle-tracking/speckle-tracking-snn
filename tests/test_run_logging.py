"""Tests of logging a run in run_logging.py, on made-up windows.

wandb runs in its offline mode or is turned off, so the tests upload nothing and need
no login.
"""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
import wandb

from speckle_tracking.dataset import WindowDataset
from speckle_tracking.encoding import Crop, EncodingSettings
from speckle_tracking.labels import SineLabel
from speckle_tracking.models import build_model
from speckle_tracking.run_config import RunConfig
from speckle_tracking.run_logging import (
    RunLog,
    relative_rmse_per_recording,
    run_settings,
    sine_fit_errors_per_recording,
)

FRAME_SHAPE = (2, 8, 16)  # channels, rows, columns
STEPS = 20
WARMUP_STEPS = 5
AMPLITUDES_MM = {"A_100_F_50": 0.05, "A_400.5_F_50": 0.2}  # mm, by recording name
WINDOWS_PER_RECORDING = 2

CONFIG = RunConfig(
    name="made_up_run",
    data_folder=Path("made_up"),
    split_file=Path("split.toml"),
    reference="A_100_F_50",
    encoding=EncodingSettings(
        reference_crop=Crop(top=0, left=0, height=32, width=64),
        step_us=1000,
        block_px=4,
        window_steps=STEPS,
    ),
    model={
        "name": "ConvSNN",
        "beta": 0.9,
        "output_beta": 0.9,
        "conv_channels": [8, 16],
        "recurrent": False,
    },
    warmup_steps=WARMUP_STEPS,
    epochs=2,
    batch_size=2,
    learning_rate=1e-3,
    seed=0,
)


@pytest.fixture
def dataset() -> WindowDataset:
    """Return a WindowDataset of made-up windows, built without any recordings.

    Every recording in AMPLITUDES_MM has WINDOWS_PER_RECORDING windows of empty
    frames, labeled with a 50 Hz sine wave of the recording's amplitude.
    """
    step_end_us = np.arange(1, WINDOWS_PER_RECORDING * STEPS + 1) * 1000
    step_end_us = step_end_us.reshape(WINDOWS_PER_RECORDING, STEPS)
    labels = {
        name: SineLabel(f=50.0, A=amplitude, phi=0.0)
        for name, amplitude in AMPLITUDES_MM.items()
    }
    displacement = np.concatenate(
        [label.displacement(step_end_us) for label in labels.values()]
    )

    # Skips __init__, which reads the windows from .aedat4 files.
    made_up = WindowDataset.__new__(WindowDataset)
    made_up.labels = labels
    made_up.window_recordings = [
        name for name in labels for _ in range(WINDOWS_PER_RECORDING)
    ]
    made_up.step_end_us = np.concatenate([step_end_us] * len(labels))
    made_up.displacement = torch.from_numpy(displacement.astype(np.float32))
    made_up.frames = torch.zeros(len(displacement), STEPS, *FRAME_SHAPE)
    made_up.is_real_step = torch.ones(len(displacement), STEPS, dtype=torch.bool)
    return made_up


def test_run_settings_hold_every_setting_and_the_recordings(
    dataset: WindowDataset,
) -> None:
    """Every field of RunConfig is there, with the crop and model, and the names."""
    settings = run_settings(CONFIG, dataset, dataset)

    assert {field.name for field in fields(RunConfig)} <= set(settings)
    assert settings["encoding"]["reference_crop"]["width"] == 64
    assert settings["model"] == CONFIG.model
    assert settings["recordings"]["validation"] == list(AMPLITUDES_MM)


def test_relative_rmse_is_1_for_predicting_0_and_0_for_the_label(
    dataset: WindowDataset,
) -> None:
    """Recording 1 predicted as its label gives 0; recording 2 as 0 gives 1."""
    predicted = dataset.displacement.clone()
    predicted[WINDOWS_PER_RECORDING:] = 0
    # An error in the warm-up, which must not count.
    predicted[:, :WARMUP_STEPS] = 1.0

    relative_rmse = relative_rmse_per_recording(predicted, dataset, WARMUP_STEPS)

    assert relative_rmse == {"A_100_F_50": 0.0, "A_400.5_F_50": 1.0}


def test_relative_rmse_ignores_padding(dataset: WindowDataset) -> None:
    """An error at steps marked as padding doesn't count."""
    predicted = dataset.displacement.clone()
    dataset.is_real_step[:, -3:] = False
    predicted[:, -3:] = 1.0

    relative_rmse = relative_rmse_per_recording(predicted, dataset, WARMUP_STEPS)

    assert relative_rmse == {"A_100_F_50": 0.0, "A_400.5_F_50": 0.0}


def test_sine_fit_errors_are_0_for_the_label_and_skip_a_still_plate(
    dataset: WindowDataset,
) -> None:
    """The label as output gives no errors; a still plate's recording is left out."""
    predicted = dataset.displacement.clone()
    # An error in the warm-up, which must not count.
    predicted[:, :WARMUP_STEPS] = 1.0
    dataset.labels["A_100_F_50"] = SineLabel(f=0.0, A=0.0, phi=0.0)

    errors = sine_fit_errors_per_recording(predicted, dataset, WARMUP_STEPS)

    assert list(errors) == ["A_400.5_F_50"]
    recording_errors = errors["A_400.5_F_50"]
    assert recording_errors.amplitude_error == pytest.approx(0, abs=1e-6)
    assert recording_errors.lag_deg == pytest.approx(0, abs=1e-3)
    assert recording_errors.offset == pytest.approx(0, abs=1e-6)
    assert recording_errors.noise == pytest.approx(0, abs=1e-6)


def test_run_log_keeps_the_best_epoch_and_saves_the_picture(
    dataset: WindowDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of three epochs, the second has the lowest validation RMSE and is kept."""
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    model = build_model(CONFIG.model, FRAME_SHAPE)
    predicted = torch.zeros_like(dataset.displacement)

    with RunLog(CONFIG, dataset, dataset, model, tmp_path, use_wandb=True) as run_log:
        assert wandb.run is not None
        summary = wandb.run.summary
        for epoch, validation_rmse_um in [(1, 90.0), (2, 70.0), (3, 80.0)]:
            run_log.add_epoch(
                epoch, 100.0, validation_rmse_um, predicted, model, [1.0]
            )
        run_log.add_validation_picture(predicted)

        assert summary["best/epoch"] == 2
        assert summary["best/val_rmse_um"] == 70.0
        assert summary["val_recordings/A_400_5_F_50"] == 1.0
        # Predicting 0 fits a sine wave of amplitude 0 and no offset.
        assert summary["val_amplitude_error_um/A_400_5_F_50"] == pytest.approx(-200)
        assert summary["val_offset_um/A_400_5_F_50"] == pytest.approx(0)
        assert summary["decay_rate/lif1"] == pytest.approx(0.9)

    assert (tmp_path / "validation_windows.png").exists()


def test_run_log_without_wandb_only_saves_the_picture(
    dataset: WindowDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picture is the only file in the run's folder, so wandb has written none."""
    # Online unless RunLog turns wandb off, whatever the computer's own setting is.
    monkeypatch.delenv("WANDB_MODE", raising=False)
    model = build_model(CONFIG.model, FRAME_SHAPE)
    predicted = torch.zeros_like(dataset.displacement)

    with RunLog(CONFIG, dataset, dataset, model, tmp_path, use_wandb=False) as run_log:
        run_log.add_epoch(1, 100.0, 90.0, predicted, model, [1.0])
        run_log.add_validation_picture(predicted)

    assert [path.name for path in tmp_path.iterdir()] == ["validation_windows.png"]

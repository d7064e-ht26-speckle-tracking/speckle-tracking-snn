"""Evaluate a trained run on one set of recordings, window by window.

Usage, from the repo root:
uv run scripts/evaluate.py runs/run_first_pipeline [--set training|validation|test]

The model is evaluated as it was trained: on windows that each start from rest,
scored after the warm-up, where a window is a whole recording if the run file says
so. For each recording, the script prints and saves to
evaluation_<set>.csv in the run's folder: the RMSE, the RMSE of always
predicting 0, the amplitude error (all in µm), the phase lag in degrees and in ms,
positive when the output lags behind the label, the offset, positive when the
output is too high, and the noise around the fitted sine wave (both in µm).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from speckle_tracking.dataset import load_set
from speckle_tracking.metrics import rmse, sine_fit_errors
from speckle_tracking.models import build_model
from speckle_tracking.run_config import read_run_config
from speckle_tracking.training import predict, scored_steps

COLUMNS = [
    "recording",
    "rmse_um",
    "zero_rmse_um",
    "amplitude_error_um",
    "phase_lag_deg",
    "phase_lag_ms",
    "offset_um",
    "noise_um",
]


def main() -> None:
    """Evaluate one run on one set and write the results per recording."""
    parser = argparse.ArgumentParser(description="Evaluate a trained run.")
    parser.add_argument("run_folder", type=Path, help="a run's folder in runs/")
    parser.add_argument(
        "--set", default="validation", choices=["training", "validation", "test"]
    )
    arguments = parser.parse_args()
    run_folder: Path = arguments.run_folder

    config = read_run_config(run_folder / f"{run_folder.name}.toml")
    # The copy saved at training time, the split the model was trained with.
    dataset = load_set(config, run_folder / config.split_file.name, arguments.set)
    model = build_model(config.model, dataset.frame_shape)
    model.load_state_dict(torch.load(run_folder / "model.pt"))

    predicted = predict(model, dataset.frames, config.batch_size).numpy()
    target = dataset.displacement.numpy()
    window_recordings = np.array(dataset.window_recordings)
    scored = scored_steps(dataset.is_real_step, config.warmup_steps).numpy()

    results = []
    for name, label in dataset.labels.items():
        in_recording = window_recordings == name
        recording_scored = scored[in_recording]
        recording_predicted = predicted[in_recording][recording_scored]
        recording_target = target[in_recording][recording_scored]
        times = dataset.step_end_us[in_recording][recording_scored]

        errors = sine_fit_errors(times, recording_predicted, label)
        results.append(
            [
                name,
                rmse(recording_predicted, recording_target) * 1e3,
                rmse(np.zeros_like(recording_target), recording_target) * 1e3,
                errors.amplitude_error * 1e3,
                errors.lag_deg,
                errors.lag_ms,
                errors.offset * 1e3,
                errors.noise * 1e3,
            ]
        )

    with (run_folder / f"evaluation_{arguments.set}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for row in results:
            writer.writerow([row[0], *(f"{value:.2f}" for value in row[1:])])

    print(
        f"{'recording':16s} {'RMSE':>8s} {'RMSE of 0':>10s}"
        f" {'ampl. err':>10s} {'lag':>7s} {'lag':>7s} {'offset':>9s} {'noise':>8s}"
    )
    for row in results:
        name, rmse_um, zero_rmse_um, amplitude_error_um = row[:4]
        lag_deg, lag_ms, offset_um, noise_um = row[4:]
        print(
            f"{name:16s} {rmse_um:6.1f}µm {zero_rmse_um:8.1f}µm"
            f" {amplitude_error_um:+8.1f}µm {lag_deg:+6.1f}° {lag_ms:+5.1f}ms"
            f" {offset_um:+7.1f}µm {noise_um:6.1f}µm"
        )


if __name__ == "__main__":
    main()

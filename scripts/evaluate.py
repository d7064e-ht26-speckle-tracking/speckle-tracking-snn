"""Evaluate a trained run on one set of recordings, window by window.

Usage, from the repo root:
uv run scripts/evaluate.py runs/run_first_pipeline [--set training|validation|test]

The model is evaluated as it was trained: on windows that each start from rest,
scored after the warm-up. For each recording, the script prints and saves to
evaluation_<set>.csv in the run's folder: the RMSE, the RMSE of always
predicting 0, the amplitude error (all in µm), and the phase lag in degrees,
positive when the output lags behind the label.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from speckle_tracking.dataset import WindowDataset
from speckle_tracking.encoding import window_step_times
from speckle_tracking.metrics import amplitude_and_phase_error, rmse
from speckle_tracking.models import ConvSNN
from speckle_tracking.run_config import read_run_config
from speckle_tracking.splits import read_split

COLUMNS = [
    "recording",
    "rmse_um",
    "zero_rmse_um",
    "amplitude_error_um",
    "phase_lag_deg",
]


def _predict(model: ConvSNN, dataset: WindowDataset, batch_size: int) -> np.ndarray:
    """Return the model's displacement in mm for every window of the dataset."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            outputs.append(model(dataset.frames[start : start + batch_size]))
    return torch.cat(outputs).numpy()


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
    split_file = run_folder / config.split_file.name
    names = getattr(read_split(split_file), arguments.set)
    if not names:
        raise SystemExit(f"The split {split_file} has no {arguments.set} set")
    dataset = WindowDataset(
        config.data_folder, names, config.reference, config.encoding
    )
    model = ConvSNN(dataset.frame_shape)
    model.load_state_dict(torch.load(run_folder / "model.pt"))

    predicted = _predict(model, dataset, config.batch_size)
    target = dataset.displacement.numpy()
    window_recordings = np.array(dataset.window_recordings)
    after_warmup = np.s_[:, config.warmup_steps :]

    results = []
    for name in names:
        in_recording = window_recordings == name
        recording_predicted = predicted[in_recording][after_warmup].ravel()
        recording_target = target[in_recording][after_warmup].ravel()
        times = window_step_times(
            int(in_recording.sum()),
            config.encoding.window_steps,
            config.encoding.step_us,
        )[after_warmup].ravel()

        amplitude_error, phase_lag = amplitude_and_phase_error(
            times, recording_predicted, dataset.labels[name]
        )
        results.append(
            [
                name,
                rmse(recording_predicted, recording_target) * 1e3,
                rmse(np.zeros_like(recording_target), recording_target) * 1e3,
                amplitude_error * 1e3,
                phase_lag,
            ]
        )

    with (run_folder / f"evaluation_{arguments.set}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for row in results:
            writer.writerow([row[0], *(f"{value:.2f}" for value in row[1:])])

    print(
        f"{'recording':16s} {'RMSE':>8s} {'RMSE of 0':>10s}"
        f" {'ampl. err':>10s} {'lag':>7s}"
    )
    for name, rmse_um, zero_rmse_um, amplitude_error_um, phase_lag_deg in results:
        print(
            f"{name:16s} {rmse_um:6.1f}µm {zero_rmse_um:8.1f}µm"
            f" {amplitude_error_um:+8.1f}µm {phase_lag_deg:+6.1f}°"
        )


if __name__ == "__main__":
    main()

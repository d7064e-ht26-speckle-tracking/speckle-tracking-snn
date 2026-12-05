"""Train the SNN as a run file describes, and save the model and its losses.

Usage, from the repo root:
uv run scripts/train.py configs/run_first_pipeline.toml

The outputs go to runs/<run name>/: copies of the run file and of its split file,
the losses per epoch (losses.csv, RMSE in µm), and the trained model's weights
(model.pt). A run whose folder already exists is refused, so that no earlier run
is overwritten.
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from speckle_tracking.dataset import WindowDataset
from speckle_tracking.models import ConvSNN
from speckle_tracking.run_config import read_run_config
from speckle_tracking.splits import read_split
from speckle_tracking.training import train_epoch, validation_loss

RUNS_FOLDER = Path("runs")


def _rmse_um(mse_mm2: float) -> float:
    """Return the root of a mean squared error in mm², in µm."""
    return float(np.sqrt(mse_mm2) * 1e3)


def main() -> None:
    """Train one run and write its outputs."""
    parser = argparse.ArgumentParser(
        description="Train the SNN as a run file describes."
    )
    parser.add_argument("run_file", type=Path, help="a run file in configs/")
    run_file: Path = parser.parse_args().run_file

    config = read_run_config(run_file)
    output_folder = RUNS_FOLDER / config.name
    output_folder.mkdir(parents=True, exist_ok=False)
    shutil.copy(run_file, output_folder / run_file.name)
    # Evaluation reads this copy, so later edits to the split file don't change it.
    shutil.copy(config.split_file, output_folder / config.split_file.name)

    torch.manual_seed(config.seed)
    split = read_split(config.split_file)
    training = WindowDataset(
        config.data_folder, split.training, config.reference, config.encoding
    )
    validation = WindowDataset(
        config.data_folder, split.validation, config.reference, config.encoding
    )
    training_batches = DataLoader(training, batch_size=config.batch_size, shuffle=True)
    validation_batches = DataLoader(validation, batch_size=config.batch_size)

    model = ConvSNN(training.frame_shape)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    with (output_folder / "losses.csv").open("w", newline="") as losses_file:
        losses = csv.writer(losses_file)
        losses.writerow(["epoch", "training_rmse_um", "validation_rmse_um"])
        for epoch in range(1, config.epochs + 1):
            training_mse = train_epoch(
                model, training_batches, optimizer, config.warmup_steps
            )
            validation_mse = validation_loss(
                model, validation_batches, config.warmup_steps
            )
            training_rmse = _rmse_um(training_mse)
            validation_rmse = _rmse_um(validation_mse)

            losses.writerow([epoch, f"{training_rmse:.2f}", f"{validation_rmse:.2f}"])
            losses_file.flush()
            print(
                f"epoch {epoch:3d}: RMSE training {training_rmse:6.1f} µm,"
                f" validation {validation_rmse:6.1f} µm",
                flush=True,
            )

    torch.save(model.state_dict(), output_folder / "model.pt")


if __name__ == "__main__":
    main()

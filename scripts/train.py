"""Train the SNN as a run file describes, and save the model and its losses.

Usage, from the repo root:
uv run scripts/train.py configs/run_first_pipeline.toml [--wandb]

The outputs go to runs/<run name>/: copies of the run file and of its split file,
the losses per epoch (losses.csv, RMSE in µm), the gradient norm of each update
before any clipping (gradient_norms.csv), the trained model's weights
(model.pt), and a picture of the model's output on the validation recordings
(validation_windows.png). A run whose folder already exists is refused, so that no
earlier run is overwritten.

With --wandb, the run's settings, scores and picture are also logged to Weights &
Biases (wandb), which needs an account. Log in once with: uv run wandb login
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from speckle_tracking.dataset import load_set
from speckle_tracking.models import build_model
from speckle_tracking.run_config import read_run_config
from speckle_tracking.run_logging import RunLog
from speckle_tracking.training import displacement_loss, predict, train_epoch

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
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="also log the run to Weights & Biases, which needs an account",
    )
    arguments = parser.parse_args()
    run_file: Path = arguments.run_file
    use_wandb: bool = arguments.wandb

    config = read_run_config(run_file)
    torch.manual_seed(config.seed)
    training = load_set(config, config.split_file, "training")
    validation = load_set(config, config.split_file, "validation")
    training_batches = DataLoader(training, batch_size=config.batch_size, shuffle=True)

    model = build_model(config.model, training.frame_shape)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = None
    if config.learning_rate_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )

    # Made only now, so a run file that can't be used leaves no folder behind.
    output_folder = RUNS_FOLDER / config.name
    output_folder.mkdir(parents=True, exist_ok=False)
    shutil.copy(run_file, output_folder / run_file.name)
    # Evaluation reads this copy, so later edits to the split file don't change it.
    shutil.copy(config.split_file, output_folder / config.split_file.name)

    with (
        RunLog(
            config, training, validation, model, output_folder, use_wandb
        ) as run_log,
        (output_folder / "losses.csv").open("w", newline="") as losses_file,
        (output_folder / "gradient_norms.csv").open("w", newline="") as norms_file,
    ):
        losses = csv.writer(losses_file)
        losses.writerow(["epoch", "training_rmse_um", "validation_rmse_um"])
        norms = csv.writer(norms_file)
        norms.writerow(["epoch", "update", "gradient_norm"])
        for epoch in range(1, config.epochs + 1):
            epoch_result = train_epoch(
                model,
                training_batches,
                optimizer,
                config.warmup_steps,
                config.max_gradient_norm,
            )
            validation_predicted = predict(
                model, validation.frames, config.batch_size
            )
            validation_mse = displacement_loss(
                validation_predicted,
                validation.displacement,
                config.warmup_steps,
                validation.is_real_step,
            )
            training_rmse = _rmse_um(epoch_result.mean_loss)
            validation_rmse = _rmse_um(validation_mse.item())

            losses.writerow([epoch, f"{training_rmse:.2f}", f"{validation_rmse:.2f}"])
            losses_file.flush()
            for update, gradient_norm in enumerate(epoch_result.gradient_norms, 1):
                norms.writerow([epoch, update, f"{gradient_norm:.4g}"])
            norms_file.flush()
            run_log.add_epoch(
                epoch,
                training_rmse,
                validation_rmse,
                validation_predicted,
                model,
                epoch_result.gradient_norms,
            )
            if scheduler is not None:
                scheduler.step()
            print(
                f"epoch {epoch:3d}: RMSE training {training_rmse:6.1f} µm,"
                f" validation {validation_rmse:6.1f} µm",
                flush=True,
            )

        torch.save(model.state_dict(), output_folder / "model.pt")
        last_predicted = predict(model, validation.frames, config.batch_size)
        run_log.add_validation_picture(last_predicted)


if __name__ == "__main__":
    main()

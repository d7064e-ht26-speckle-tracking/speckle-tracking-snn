"""Logging a training run to Weights & Biases (wandb), a website for comparing runs.

Logging to wandb is optional. Without it, a run needs no wandb account, and only the
picture of the validation windows is saved, in the run's folder.

The wandb run's config holds every setting of the run file, so a setting added to
RunConfig is logged without any change here. Scores are named train/, val/,
val_recordings/, val_amplitude_error_um/, val_phase_lag_deg/, val_phase_lag_ms/,
val_offset_um/, val_noise_um/, decay_rate/ or gradient/, and wandb shows each prefix
as its own section. Each RMSE is also given relative to the RMSE of always predicting
0, so a value below 1 means that the model has learned something.

Public API
----------
RunLog — the wandb run of one training run.
run_settings — every setting of a run, and the recordings in each set.
relative_rmse_per_recording — each recording's RMSE relative to predicting 0.
sine_fit_errors_per_recording — each recording's amplitude error, phase lag, offset
    and noise.
draw_validation_windows — the model's output and the label, one window per recording.
"""

from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import snntorch as snn
import torch
import wandb
from matplotlib.figure import Figure
from torch import nn

from speckle_tracking.dataset import WindowDataset
from speckle_tracking.metrics import SineFitErrors, rmse, sine_fit_errors
from speckle_tracking.run_config import RunConfig
from speckle_tracking.training import scored_steps

WANDB_PROJECT = "speckle-tracking-snn"

_OUTPUT_COLOR = "#257de0"
_LABEL_COLOR = "#e8a33d"
_WARMUP_COLOR = "#e6e6e6"
# A whole recording has too many cycles to read in one plot, so only its start is drawn.
_SHOWN_MS = 500  # ms
# All plots share one y-axis, spanning this multiple of the largest amplitude each way.
_AMPLITUDES_SHOWN = 1.5


def run_settings(
    config: RunConfig, training: WindowDataset, validation: WindowDataset
) -> dict[str, Any]:
    """Return every setting of a run, and the names of the recordings in each set."""
    recordings = {
        "training": list(training.labels),
        "validation": list(validation.labels),
    }
    return asdict(config) | {"recordings": recordings}


def _rmse_um(
    predicted: torch.Tensor, target: torch.Tensor, scored: torch.Tensor
) -> float:
    """Return the RMSE in µm over the scored time steps.

    Parameters
    ----------
    predicted — the displacement in mm, with shape (windows, time steps).
    target — the label's displacement in mm, of the same shape.
    scored — True at each time step that counts, of the same shape, from
        training.scored_steps.
    """
    return rmse(predicted[scored].numpy(), target[scored].numpy()) * 1e3


def relative_rmse_per_recording(
    predicted: torch.Tensor, dataset: WindowDataset, warmup_steps: int
) -> dict[str, float]:
    """Return each recording's RMSE divided by its RMSE of always predicting 0.

    Parameters
    ----------
    predicted — the model's displacement in mm for every window of the dataset,
        with shape (windows, time steps).
    dataset — the windows and labels the model was run on.
    warmup_steps — the time steps at the start of each window left out.
    """
    window_recordings = np.array(dataset.window_recordings)
    scored = scored_steps(dataset.is_real_step, warmup_steps)

    relative_rmse = {}
    for name in dataset.labels:
        in_recording = torch.from_numpy(window_recordings == name)
        target = dataset.displacement[in_recording]
        recording_scored = scored[in_recording]
        recording_rmse_um = _rmse_um(predicted[in_recording], target, recording_scored)
        zero_rmse_um = _rmse_um(torch.zeros_like(target), target, recording_scored)
        relative_rmse[name] = recording_rmse_um / zero_rmse_um

    return relative_rmse


def sine_fit_errors_per_recording(
    predicted: torch.Tensor, dataset: WindowDataset, warmup_steps: int
) -> dict[str, SineFitErrors]:
    """Return each moving recording's amplitude error, phase lag, offset and noise.

    A still plate's recording is left out, since its label has no phase.

    Parameters
    ----------
    predicted — the model's displacement in mm for every window of the dataset,
        with shape (windows, time steps).
    dataset — the windows and labels the model was run on.
    warmup_steps — the time steps at the start of each window left out.
    """
    window_recordings = np.array(dataset.window_recordings)
    scored = scored_steps(dataset.is_real_step, warmup_steps).numpy()

    errors = {}
    for name, label in dataset.labels.items():
        if label.A == 0:
            continue
        in_recording = window_recordings == name
        recording_scored = scored[in_recording]
        t = dataset.step_end_us[in_recording][recording_scored]
        recording_predicted = predicted.numpy()[in_recording][recording_scored]
        errors[name] = sine_fit_errors(t, recording_predicted, label)

    return errors


def _sine_fit_scores(errors: dict[str, SineFitErrors]) -> dict[str, float]:
    """Return the wandb scores of each recording's sine-fit errors, in µm and ms."""
    scores = {}
    for name, recording_errors in errors.items():
        # wandb can read a period in a score's name as a nested key.
        key = name.replace(".", "_")
        scores[f"val_amplitude_error_um/{key}"] = recording_errors.amplitude_error * 1e3
        scores[f"val_phase_lag_deg/{key}"] = recording_errors.lag_deg
        scores[f"val_phase_lag_ms/{key}"] = recording_errors.lag_ms
        scores[f"val_offset_um/{key}"] = recording_errors.offset * 1e3
        scores[f"val_noise_um/{key}"] = recording_errors.noise * 1e3
    return scores


def _decay_rates(model: nn.Module) -> dict[str, float]:
    """Return the membrane decay rate beta of each layer of LIF neurons, by name."""
    return {
        name: float(layer.beta.detach().clamp(0, 1))
        for name, layer in model.named_modules()
        if isinstance(layer, snn.LIF)
    }


def draw_validation_windows(
    predicted: torch.Tensor, dataset: WindowDataset, warmup_steps: int
) -> Figure:
    """Draw the model's output and the label at the start of each recording.

    Each recording's first window is drawn, up to its first _SHOWN_MS. All plots
    share one y-axis, so that amplitudes can be compared between recordings; it
    spans _AMPLITUDES_SHOWN times the largest label amplitude each way, and output
    beyond that is cut off.

    Parameters
    ----------
    predicted — the model's displacement in mm for every window of the dataset,
        with shape (windows, time steps).
    dataset — the windows and labels the model was run on.
    warmup_steps — the time steps at the start of each window left out of the
        loss, drawn with a gray background.
    """
    names = list(dataset.labels)
    figure = Figure(figsize=(8, 2.4 * len(names) + 0.6), layout="constrained")
    all_axes = figure.subplots(
        len(names), 1, sharex=True, sharey=True, squeeze=False
    )[:, 0]

    for axes, name in zip(all_axes, names, strict=True):
        window = dataset.window_recordings.index(name)
        all_time_ms = dataset.step_end_us[window] / 1e3  # ms
        shown = dataset.is_real_step[window].numpy() & (all_time_ms <= _SHOWN_MS)
        time_ms = all_time_ms[shown]
        label_um = dataset.displacement[window].numpy()[shown] * 1e3  # µm
        output_um = predicted[window].numpy()[shown] * 1e3  # µm

        warmup_end_ms = time_ms[warmup_steps]
        axes.axvspan(0, warmup_end_ms, color=_WARMUP_COLOR, label="warm-up")
        axes.plot(time_ms, label_um, color=_LABEL_COLOR, linewidth=2, label="label")
        axes.plot(
            time_ms, output_um, color=_OUTPUT_COLOR, linewidth=1.5, label="model output"
        )

        axes.set_title(name, loc="left")
        axes.set_ylabel("displacement (µm)")
        axes.margins(x=0)
        axes.spines[["top", "right"]].set_visible(False)

    largest_amplitude_um = max(label.A for label in dataset.labels.values()) * 1e3
    if largest_amplitude_um > 0:
        limit_um = _AMPLITUDES_SHOWN * largest_amplitude_um
        all_axes[0].set_ylim(-limit_um, limit_um)
    all_axes[-1].set_xlabel("time since the recording's first event (ms)")
    handles, labels = all_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=3, frameon=False)

    return figure


class RunLog:
    """The wandb run of one training run, used as a context manager.

    Leaving the context ends the wandb run, and marks it as failed if an error
    stopped the training.
    """

    def __init__(
        self,
        config: RunConfig,
        training: WindowDataset,
        validation: WindowDataset,
        model: nn.Module,
        output_folder: Path,
        use_wandb: bool,
    ) -> None:
        """Start the wandb run and log what is known before the training.

        Parameters
        ----------
        config — every setting of the run.
        training — the training windows.
        validation — the validation windows.
        model — the model to be trained.
        output_folder — the run's folder in runs/, where wandb keeps its local
            files and the picture of the validation windows is saved.
        use_wandb — whether the run is logged to wandb; if not, wandb ignores
            everything it is given, and no login is needed.
        """
        self._validation = validation
        self._warmup_steps = config.warmup_steps
        self._output_folder = output_folder
        self._training_zero_rmse_um = _rmse_um(
            torch.zeros_like(training.displacement),
            training.displacement,
            scored_steps(training.is_real_step, config.warmup_steps),
        )
        self._validation_zero_rmse_um = _rmse_um(
            torch.zeros_like(validation.displacement),
            validation.displacement,
            scored_steps(validation.is_real_step, config.warmup_steps),
        )
        self._best_validation_rmse_um = float("inf")

        self._run = wandb.init(
            project=WANDB_PROJECT,
            name=config.name,
            config=run_settings(config, training, validation),
            dir=output_folder,
            # None leaves the choice between online and offline to WANDB_MODE.
            mode=None if use_wandb else "disabled",
        )
        self._run.summary.update(
            {
                "train/windows": len(training),
                "train/zero_rmse_um": self._training_zero_rmse_um,
                "val/windows": len(validation),
                "val/zero_rmse_um": self._validation_zero_rmse_um,
                "model/parameters": sum(p.numel() for p in model.parameters()),
            }
        )

    def __enter__(self) -> Self:
        """Return the log itself."""
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """End the wandb run, as failed if an error stopped the training."""
        self._run.finish(exit_code=0 if error_type is None else 1)

    def add_epoch(
        self,
        epoch: int,
        training_rmse_um: float,
        validation_rmse_um: float,
        validation_predicted: torch.Tensor,
        model: nn.Module,
        gradient_norms: list[float],
    ) -> None:
        """Log one epoch's scores and, if it is the best so far, the best epoch.

        Parameters
        ----------
        epoch — the number of passes over the training windows so far.
        training_rmse_um — the RMSE on the training windows in µm.
        validation_rmse_um — the RMSE on the validation windows in µm.
        validation_predicted — the model's displacement in mm for every validation
            window, with shape (windows, time steps).
        model — the model after the epoch.
        gradient_norms — the gradient norm at each update of the epoch, before any
            clipping; the largest and the median are logged.
        """
        scores = {
            "train/rmse_um": training_rmse_um,
            "train/relative_rmse": training_rmse_um / self._training_zero_rmse_um,
            "val/rmse_um": validation_rmse_um,
            "val/relative_rmse": validation_rmse_um / self._validation_zero_rmse_um,
        }
        relative_rmse = relative_rmse_per_recording(
            validation_predicted, self._validation, self._warmup_steps
        )
        for name, value in relative_rmse.items():
            # wandb can read a period in a score's name as a nested key.
            scores[f"val_recordings/{name.replace('.', '_')}"] = value
        sine_errors = sine_fit_errors_per_recording(
            validation_predicted, self._validation, self._warmup_steps
        )
        scores |= _sine_fit_scores(sine_errors)
        for name, decay_rate in _decay_rates(model).items():
            scores[f"decay_rate/{name}"] = decay_rate
        # wandb counts its steps in epochs, so the norms per update are only summarized.
        scores["gradient/max_norm"] = max(gradient_norms)
        scores["gradient/median_norm"] = float(np.median(gradient_norms))
        self._run.log(scores, step=epoch, commit=True)

        if validation_rmse_um < self._best_validation_rmse_um:
            self._best_validation_rmse_um = validation_rmse_um
            self._run.summary.update(
                {"best/val_rmse_um": validation_rmse_um, "best/epoch": epoch}
            )

    def add_validation_picture(self, validation_predicted: torch.Tensor) -> None:
        """Save and log a picture of the model's output and the label.

        Parameters
        ----------
        validation_predicted — the model's displacement in mm for every validation
            window, with shape (windows, time steps).
        """
        figure = draw_validation_windows(
            validation_predicted, self._validation, self._warmup_steps
        )
        picture_path = self._output_folder / "validation_windows.png"
        figure.savefig(picture_path, dpi=120)
        self._run.log({"val/windows_picture": wandb.Image(str(picture_path))})

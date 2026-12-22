"""The settings of one training run, read from a TOML file in configs/.

A run file names the recordings and the split, and holds the encoding, model and
training settings, so that a run can be repeated exactly and two runs can be
compared by comparing their files.

Public API
----------
RunConfig — every setting of one training run.
read_run_config — read a run file into a RunConfig.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from speckle_tracking.encoding import Crop, EncodingSettings

_LEARNING_RATE_SCHEDULES = ("constant", "cosine")


@dataclass(frozen=True)
class RunConfig:
    """Every setting of one training run.

    Attributes
    ----------
    name — the run's name, the run file's name without its extension.
    data_folder — the folder that holds the .aedat4 recordings.
    split_file — the split file that assigns the recordings to sets.
    reference — the recording that sets the sign of every label and the
        position of the crop.
    encoding — the crop, time step, block size and window length.
    model — the name of the model class and its settings, which differ between
        classes and are read by models.build_model.
    warmup_steps — the time steps at the start of each window left out of the loss.
    epochs — the number of passes over the training windows.
    batch_size — the number of windows per optimizer step; 1 when each window is
        a whole recording, since the recordings differ in length.
    learning_rate — the learning rate of the Adam optimizer.
    seed — the seed of PyTorch's random numbers, which set the starting weights
        and the order of the windows.
    max_gradient_norm — the largest gradient norm an update may use, a larger
        gradient being scaled down to it; 0, the default, for no limit.
    learning_rate_schedule — how the learning rate changes over the epochs:
        "constant", the default, or "cosine", which lowers it after each epoch
        along half a cosine, from learning_rate at the start to 0 after the last.
    """

    name: str
    data_folder: Path
    split_file: Path
    reference: str
    encoding: EncodingSettings
    model: dict[str, Any]
    warmup_steps: int
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    max_gradient_norm: float = 0.0
    learning_rate_schedule: str = "constant"


def _window_steps(value: int | str) -> int | None:
    """Return a run file's window length: a number of steps, or None for "whole"."""
    if value == "whole":
        return None
    if isinstance(value, str):
        raise ValueError(f'window_steps must be a number or "whole", not {value!r}')
    return value


def read_run_config(path: Path) -> RunConfig:
    """Read a run file; its paths are relative to the repo root.

    Raises ValueError if window_steps is neither a number nor "whole", if it is
    "whole" and batch_size isn't 1, or if learning_rate_schedule is neither
    "constant" nor "cosine".
    """
    with path.open("rb") as file:
        settings = tomllib.load(file)
    encoding = settings["encoding"]
    training = settings["training"]
    window_steps = _window_steps(encoding["window_steps"])
    if window_steps is None and training["batch_size"] != 1:
        raise ValueError("Whole recordings differ in length, so batch_size must be 1")
    schedule = training.get("learning_rate_schedule", "constant")
    if schedule not in _LEARNING_RATE_SCHEDULES:
        raise ValueError(
            f"learning_rate_schedule must be one of {_LEARNING_RATE_SCHEDULES},"
            f" not {schedule!r}"
        )

    return RunConfig(
        name=path.stem,
        data_folder=Path(settings["data_folder"]),
        split_file=Path(settings["split_file"]),
        reference=settings["reference"],
        encoding=EncodingSettings(
            reference_crop=Crop(**encoding["crop"]),
            step_us=encoding["step_us"],
            block_px=encoding["block_px"],
            window_steps=window_steps,
        ),
        model=settings["model"],
        warmup_steps=training["warmup_steps"],
        epochs=training["epochs"],
        batch_size=training["batch_size"],
        learning_rate=training["learning_rate"],
        seed=training["seed"],
        max_gradient_norm=training.get("max_gradient_norm", 0.0),
        learning_rate_schedule=schedule,
    )

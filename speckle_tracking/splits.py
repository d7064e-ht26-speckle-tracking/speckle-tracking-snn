"""Assigning whole recordings to training, validation and test sets.

Each dataset has a split file in configs/ that lists its recordings by name under
training, validation and, optionally, test. Whole recordings are assigned before
any windows are cut, so windows from one recording never end up in two sets.

Public API
----------
Split — the recording names in each set.
read_split — read a split file and check that no recording is in two sets.
"""

import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_SET_NAMES = ("training", "validation", "test")


@dataclass(frozen=True)
class Split:
    """The names of the recordings in each set, without the .aedat4 extension.

    Attributes
    ----------
    training — the recordings the model is trained on.
    validation — the recordings used to compare models and settings.
    test — the recordings held out until the end; empty if the split has none.
    """

    training: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


def read_split(path: Path) -> Split:
    """Read a split file, a TOML file with a list of recording names per set.

    The training and validation sets must be listed and the test set may be left
    out. Raises ValueError if the file names an unknown set, leaves out training
    or validation, or lists a recording more than once.
    """
    with path.open("rb") as file:
        sets = tomllib.load(file)

    unknown_sets = set(sets) - set(_SET_NAMES)
    if unknown_sets:
        raise ValueError(f"Split file {path} has unknown sets {sorted(unknown_sets)}")
    missing_sets = {"training", "validation"} - set(sets)
    if missing_sets:
        raise ValueError(f"Split file {path} lacks the sets {sorted(missing_sets)}")

    split = Split(
        training=tuple(sets["training"]),
        validation=tuple(sets["validation"]),
        test=tuple(sets.get("test", [])),
    )

    every_name = split.training + split.validation + split.test
    repeated = [name for name, count in Counter(every_name).items() if count > 1]
    if repeated:
        raise ValueError(f"Split file {path} lists {repeated} more than once")

    return split

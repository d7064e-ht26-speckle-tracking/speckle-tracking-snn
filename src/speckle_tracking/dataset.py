"""PyTorch dataset of encoded windows from a set of recordings.

Each recording is read, labeled, encoded and cut into windows once, when the
dataset is built, and all windows are kept in memory. When each window is a whole
recording, the windows differ in length, so they are padded at the end with empty
steps to the longest, and a mask marks the real steps.

Public API
----------
WindowDataset — the windows of frames and labels from a list of recordings.
load_set — build the WindowDataset of one set of a split, with a run's settings.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

from speckle_tracking.encoding import (
    EncodingSettings,
    cut_windows,
    encode_recording,
    place_crop,
)
from speckle_tracking.labels import SineLabel, make_sine_label
from speckle_tracking.recordings import Recording, read_recording
from speckle_tracking.reference_matching import (
    estimate_camera_shift,
    half_cycle_map,
    match_sign,
)
from speckle_tracking.run_config import RunConfig
from speckle_tracking.splits import read_split


def _encode_windows(
    recording: Recording,
    label: SineLabel,
    shift: tuple[int, int],
    settings: EncodingSettings,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return a recording's windows of frames, step end times and displacement.

    The displacement is the label at the end of each time step, so that the events
    in a frame all come before the displacement the model is asked for. The shift
    is the recording's camera shift from the reference.
    """
    crop = place_crop(settings.reference_crop, shift, recording)
    frames, step_end_us = encode_recording(
        recording, crop, settings.step_us, settings.block_px
    )
    displacement = label.displacement(step_end_us)

    return (
        cut_windows(frames, settings.window_steps),
        cut_windows(step_end_us, settings.window_steps),
        cut_windows(displacement, settings.window_steps),
    )


def _pad_steps[T: np.generic](windows: npt.NDArray[T], steps: int) -> npt.NDArray[T]:
    """Return windows padded with zeros after their last step, to a number of steps.

    Parameters
    ----------
    windows — values per window and time step, with shape (windows, time steps,
        ...).
    steps — the number of time steps after padding.
    """
    padding = [(0, 0)] * windows.ndim
    padding[1] = (0, steps - windows.shape[1])
    return np.pad(windows, padding)


class WindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """The windows of event-count frames and displacement labels of some recordings.

    Each item is a pair of tensors: the frames of one window, with shape
    (time steps, 2, rows, columns), where channel 0 counts OFF events and
    channel 1 ON events; and the displacement in mm at the end of each time step.
    An item holds only the window's real steps, without padding.

    Attributes
    ----------
    frames — the frames of every window, stacked along the first axis.
    displacement — the displacement of every window, stacked along the first axis.
    is_real_step — True at each real time step of every window and False at its
        padding, with shape (windows, time steps).
    window_recordings — the name of the recording that each window comes from.
    step_end_us — the end time of each time step of every window, in microseconds
        since the first event of the window's recording, with shape (windows,
        time steps).
    labels — each recording's sine-wave label, with its sign matched, by name.
    """

    def __init__(
        self,
        folder: Path,
        names: Sequence[str],
        reference_name: str,
        settings: EncodingSettings,
    ) -> None:
        """Read, label, encode and cut into windows the named recordings.

        Parameters
        ----------
        folder — the folder that holds the .aedat4 files.
        names — the recordings to include, without the .aedat4 extension.
        reference_name — the recording that sets the sign of every label and the
            position of the crop.
        settings — the crop, time step, block size and window length.
        """
        reference = read_recording(folder / f"{reference_name}.aedat4")
        reference_map = half_cycle_map(reference, make_sine_label(reference))

        frame_windows = []
        step_end_windows = []
        displacement_windows = []
        self.window_recordings: list[str] = []
        self.labels: dict[str, SineLabel] = {}
        for name in names:
            recording = read_recording(folder / f"{name}.aedat4")
            # One shift places both the crop and the sign comparison.
            shift = estimate_camera_shift(recording, reference)
            label = match_sign(
                make_sine_label(recording), recording, reference_map, shift
            )
            frames, step_end_us, displacement = _encode_windows(
                recording, label, shift, settings
            )
            self.labels[name] = label
            frame_windows.append(frames)
            step_end_windows.append(step_end_us)
            displacement_windows.append(displacement)
            self.window_recordings += [name] * len(frames)

        steps = max(windows.shape[1] for windows in frame_windows)
        real_steps = np.concatenate(
            [[windows.shape[1]] * len(windows) for windows in frame_windows]
        )
        self.is_real_step = torch.from_numpy(np.arange(steps) < real_steps[:, None])
        self.frames = torch.from_numpy(
            np.concatenate([_pad_steps(windows, steps) for windows in frame_windows])
        )
        self.step_end_us = np.concatenate(
            [_pad_steps(windows, steps) for windows in step_end_windows]
        )
        all_displacement = np.concatenate(
            [_pad_steps(windows, steps) for windows in displacement_windows]
        )
        self.displacement = torch.from_numpy(all_displacement.astype(np.float32))

    @property
    def frame_shape(self) -> tuple[int, int, int]:
        """Return the channels, rows and columns of one frame."""
        _, _, channels, rows, columns = self.frames.shape
        return channels, rows, columns

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the frames and the displacement of one window's real steps."""
        real_steps = int(self.is_real_step[index].sum())
        return (
            self.frames[index, :real_steps],
            self.displacement[index, :real_steps],
        )


def load_set(
    config: RunConfig,
    split_file: Path,
    set_name: Literal["training", "validation", "test"],
) -> WindowDataset:
    """Build the WindowDataset of one set of a split, with a run's settings.

    Raises ValueError if the split lists no recordings in the set.

    Parameters
    ----------
    config — the run's settings: the data folder, the reference recording and
        the encoding.
    split_file — the split file that lists the set's recordings: the one the run
        file names when training, the copy in the run's folder when evaluating.
    set_name — the set to build.
    """
    split = read_split(split_file)
    names: tuple[str, ...] = getattr(split, set_name)
    if not names:
        raise ValueError(f"Split file {split_file} has no {set_name} set")

    return WindowDataset(config.data_folder, names, config.reference, config.encoding)

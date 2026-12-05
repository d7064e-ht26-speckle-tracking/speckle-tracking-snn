"""Turning a recording into ON/OFF event-count frames, one per time step.

The frames cover a crop of the sensor that is fixed on the plate in a reference
recording and moved by each recording's camera shift, so every recording shows the
same part of the plate. Square blocks of pixels are summed to make the frames
smaller.

Public API
----------
Crop — a rectangle of pixels on the sensor.
place_crop — a crop fixed in the reference, moved to the same scene in a recording.
encode_recording — a recording's event-count frames and its label at each step.
cut_windows — consecutive, non-overlapping windows of frames and labels.
window_step_times — the time in the recording of each step of each window.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from speckle_tracking.alignment import estimate_camera_shift
from speckle_tracking.labels import SineLabel
from speckle_tracking.recordings import Recording


@dataclass(frozen=True)
class Crop:
    """A rectangle of pixels on the sensor.

    Attributes
    ----------
    top — the first row of the rectangle.
    left — the first column of the rectangle.
    height — the number of rows.
    width — the number of columns.
    """

    top: int
    left: int
    height: int
    width: int


def place_crop(
    reference_crop: Crop, recording: Recording, reference: Recording
) -> Crop:
    """Return the crop that shows the scene of reference_crop in another recording."""
    rows, columns = estimate_camera_shift(recording, reference)
    crop = Crop(
        top=reference_crop.top + rows,
        left=reference_crop.left + columns,
        height=reference_crop.height,
        width=reference_crop.width,
    )

    sensor_width, sensor_height = recording.sensor_size
    fits_rows = 0 <= crop.top and crop.top + crop.height <= sensor_height
    fits_columns = 0 <= crop.left and crop.left + crop.width <= sensor_width
    if not (fits_rows and fits_columns):
        raise ValueError(f"Crop {crop} for {recording.name} is outside the sensor")

    return crop


def encode_recording(
    recording: Recording, label: SineLabel, crop: Crop, step_us: int, block_px: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
    """Return a recording's event-count frames and its label at the end of each step.

    The label is taken at the end of each time step, so that the events in a frame
    all come before the displacement the model is asked for. Events after the last
    whole time step are left out.

    Parameters
    ----------
    recording — the recording to encode.
    label — the recording's sine-wave label, with its sign matched.
    crop — the pixels to keep, in this recording's own coordinates.
    step_us — the length of one time step in microseconds.
    block_px — the side of the square blocks of pixels that are summed; it must
        divide the crop's height and width.

    Returns
    -------
    The frames, with shape (time steps, 2, crop height / block_px, crop width /
    block_px), where channel 0 counts OFF events and channel 1 ON events; and the
    displacement in mm at the end of each time step.
    """
    if crop.height % block_px or crop.width % block_px:
        raise ValueError(f"Block size {block_px} does not divide the crop {crop}")
    steps = int(recording.t[-1] // step_us)
    block_rows = crop.height // block_px
    block_columns = crop.width // block_px

    rows = recording.y.astype(np.int64) - crop.top
    columns = recording.x.astype(np.int64) - crop.left
    is_kept = (
        (rows >= 0)
        & (rows < crop.height)
        & (columns >= 0)
        & (columns < crop.width)
        & (recording.t < steps * step_us)
    )

    step = recording.t[is_kept] // step_us
    channel = recording.polarity[is_kept].astype(np.int64)
    block_row = rows[is_kept] // block_px
    block_column = columns[is_kept] // block_px
    shape = (steps, 2, block_rows, block_columns)
    flat_index = np.ravel_multi_index((step, channel, block_row, block_column), shape)
    counts = np.bincount(flat_index, minlength=int(np.prod(shape)))
    frames = counts.reshape(shape).astype(np.float32)

    step_ends_us = (np.arange(steps, dtype=np.int64) + 1) * step_us
    displacement = label.displacement(step_ends_us)

    return frames, displacement


def cut_windows(
    frames: npt.NDArray[np.float32],
    displacement: npt.NDArray[np.float64],
    window_steps: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
    """Return consecutive, non-overlapping windows of frames and their labels.

    Steps after the last whole window are left out.

    Returns
    -------
    The frame windows, with shape (windows, window_steps, 2, rows, columns), and
    the displacement windows, with shape (windows, window_steps).
    """
    windows = len(frames) // window_steps
    kept_steps = windows * window_steps
    frame_windows = frames[:kept_steps].reshape(
        windows, window_steps, *frames.shape[1:]
    )
    displacement_windows = displacement[:kept_steps].reshape(windows, window_steps)

    return frame_windows, displacement_windows


def window_step_times(
    windows: int, window_steps: int, step_us: int
) -> npt.NDArray[np.int64]:
    """Return the end time of each step of the windows cut from one recording.

    The windows are those of cut_windows: consecutive and starting at the
    recording's first time step, so step j of window k ends at
    (k * window_steps + j + 1) * step_us.

    Returns
    -------
    Times in microseconds since the recording's first event, with shape
    (windows, window_steps).
    """
    window_index = np.arange(windows, dtype=np.int64)[:, None]
    step_index = np.arange(window_steps, dtype=np.int64)[None, :]
    return (window_index * window_steps + step_index + 1) * step_us

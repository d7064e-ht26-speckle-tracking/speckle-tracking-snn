"""Turning a recording into ON/OFF event-count frames, one per time step.

The frames cover a crop of the sensor that is fixed on the plate in a reference
recording and moved by each recording's camera shift, so every recording shows the
same part of the plate. Square blocks of pixels are summed to make the frames
smaller.

Public API
----------
Crop — a rectangle of pixels on the sensor.
EncodingSettings — the crop, time step, block size and window length.
place_crop — a crop fixed in the reference, moved to the same scene in a recording.
encode_recording — a recording's event-count frames and the end time of each step.
cut_windows — consecutive, non-overlapping windows of any per-step values.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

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


@dataclass(frozen=True)
class EncodingSettings:
    """How recordings are encoded into windows.

    Attributes
    ----------
    reference_crop — the crop in the reference recording's own coordinates.
    step_us — the length of one time step in microseconds.
    block_px — the side of the square blocks of pixels that are summed.
    window_steps — the number of time steps in one window, or None for one window
        per whole recording.
    """

    reference_crop: Crop
    step_us: int
    block_px: int
    window_steps: int | None


def place_crop(
    reference_crop: Crop, shift: tuple[int, int], recording: Recording
) -> Crop:
    """Return the crop that shows the scene of reference_crop in another recording.

    Parameters
    ----------
    reference_crop — the crop in the reference recording's own coordinates.
    shift — the rows and columns by which the recording is shifted from the
        reference, from reference_matching.estimate_camera_shift.
    recording — the recording the crop is placed in.
    """
    rows, columns = shift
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
    recording: Recording, crop: Crop, step_us: int, block_px: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Return a recording's event-count frames and the end time of each time step.

    The events in a frame all come before the end of its time step, the time at
    which the label is taken. Events after the last whole time step are left out.

    Parameters
    ----------
    recording — the recording to encode.
    crop — the pixels to keep, in this recording's own coordinates.
    step_us — the length of one time step in microseconds.
    block_px — the side of the square blocks of pixels that are summed; it must
        divide the crop's height and width.

    Returns
    -------
    The frames, with shape (time steps, 2, crop height / block_px, crop width /
    block_px), where channel 0 counts OFF events and channel 1 ON events; and the
    end time of each time step in microseconds since the recording's first event.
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

    step_end_us = (np.arange(steps, dtype=np.int64) + 1) * step_us

    return frames, step_end_us


def cut_windows[T: np.generic](
    values: npt.NDArray[T], window_steps: int | None
) -> npt.NDArray[T]:
    """Return consecutive, non-overlapping windows of values given per time step.

    Steps after the last whole window are left out.

    Parameters
    ----------
    values — one value or array per time step along the first axis, such as the
        frames, the step end times or the displacement.
    window_steps — the number of time steps in one window, or None for one window
        of every step.

    Returns
    -------
    The windows, with shape (windows, window_steps, *values.shape[1:]).
    """
    if window_steps is None:
        return values[np.newaxis]

    windows = len(values) // window_steps
    kept_steps = windows * window_steps
    return values[:kept_steps].reshape(windows, window_steps, *values.shape[1:])

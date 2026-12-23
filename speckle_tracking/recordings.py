"""Reading event-camera recordings (.aedat4 files) into numpy arrays.

Public API
----------
Recording — the events and mean frame of one recording and the vibration values
    noted for it.
read_recording — read the events and mean frame of one .aedat4 file into a
    Recording.
parse_filename — the vibration period and peak-to-peak voltage that a recording's
    name gives.
list_recordings — the .aedat4 files in a folder, sorted by name.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import dv_processing as dv
import numpy as np
import numpy.typing as npt

# Names such as T_48.8_V_224: the period in ms and the peak-to-peak voltage in mV.
_PERIOD_NAME = re.compile(r"T_(?P<period>[\d.]+)_V_(?P<voltage>[\d.]+)")
# Names such as A_435.5_F_4.027: the peak-to-peak voltage in mV and the frequency in Hz.
_FREQUENCY_NAME = re.compile(r"A_(?P<voltage>[\d.]+)_F_(?P<frequency>[\d.]+)")


@dataclass(frozen=True)
class Recording:
    """The events and mean frame of one recording, and its noted vibration values.

    Attributes
    ----------
    name — the recording's filename without the .aedat4 extension.
    t — event times in microseconds, counted from the recording's first event.
    x — event pixel columns, from 0 to the sensor width minus 1.
    y — event pixel rows, from 0 to the sensor height minus 1.
    polarity — 1 for an ON event (brighter), 0 for an OFF event (darker).
    sensor_size — the sensor's width and height in pixels.
    mean_frame — the mean of the recording's APS frames, the camera's ordinary
        brightness images, averaged over the color channels, rows by columns.
    noted_period_ms — the vibration period in ms, noted in the filename or
        calculated from the frequency noted there.
    noted_peak_to_peak_mv — the sensor's peak-to-peak voltage noted in the
        filename, in mV.
    """

    name: str
    t: npt.NDArray[np.int64]
    x: npt.NDArray[np.int16]
    y: npt.NDArray[np.int16]
    polarity: npt.NDArray[np.int8]
    sensor_size: tuple[int, int]
    mean_frame: npt.NDArray[np.float64]
    noted_period_ms: float
    noted_peak_to_peak_mv: float


def parse_filename(name: str) -> tuple[float, float]:
    """Return the period in ms and peak-to-peak voltage in mV that a name gives.

    Parameters
    ----------
    name — a recording's filename without its extension, such as T_48.8_V_224
        (period and voltage) or A_435.5_F_4.027 (voltage and frequency).

    Returns
    -------
    The period in ms and the peak-to-peak voltage in mV; both are 0 for a
    recording of the still plate.
    """
    period_match = _PERIOD_NAME.fullmatch(name)
    if period_match is not None:
        return float(period_match["period"]), float(period_match["voltage"])

    frequency_match = _FREQUENCY_NAME.fullmatch(name)
    if frequency_match is not None:
        period_ms = 1e3 / float(frequency_match["frequency"])
        return period_ms, float(frequency_match["voltage"])

    raise ValueError(
        f"Recording name {name!r} has neither the form T_<ms>_V_<mV>"
        " nor A_<mV>_F_<Hz>"
    )


def _read_mean_frame(reader: dv.io.MonoCameraRecording) -> npt.NDArray[np.float64]:
    """Return the mean of a recording's APS frames, averaged over color channels."""
    frames = []
    while reader.isRunning("frames"):
        frame = reader.getNextFrame()
        if frame is not None:
            frames.append(frame.image)

    mean_color_frame = np.mean(frames, axis=0)  # rows, columns, colors
    return mean_color_frame.mean(axis=2)


def read_recording(path: Path) -> Recording:
    """Read the events and mean APS frame of one .aedat4 file; IMU data is skipped."""
    reader = dv.io.MonoCameraRecording(str(path))
    if not reader.isEventStreamAvailable():
        raise ValueError(f"Recording {path} has no event stream")
    if not reader.isFrameStreamAvailable():
        raise ValueError(f"Recording {path} has no frame stream")

    batches = []
    while reader.isRunning():
        batch = reader.getNextEventBatch()
        if batch is not None:
            batches.append(batch.numpy())
    events = np.concatenate(batches)
    mean_frame = _read_mean_frame(reader)

    timestamps = events["timestamp"]
    t = timestamps - timestamps[0]
    noted_period_ms, noted_peak_to_peak_mv = parse_filename(path.stem)

    return Recording(
        name=path.stem,
        t=t,
        x=events["x"],
        y=events["y"],
        polarity=events["polarity"],
        sensor_size=reader.getEventResolution(),
        mean_frame=mean_frame,
        noted_period_ms=noted_period_ms,
        noted_peak_to_peak_mv=noted_peak_to_peak_mv,
    )


def list_recordings(folder: Path) -> list[Path]:
    """Return the .aedat4 files in a folder, sorted by name."""
    return sorted(folder.glob("*.aedat4"))

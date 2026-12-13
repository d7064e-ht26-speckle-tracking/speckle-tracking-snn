"""Fixtures shared by the test files: pytest passes each one to a test that names it."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from speckle_tracking.recordings import Recording

SENSOR_SIZE = (346, 260)  # width, height in pixels, as on the DAVIS346c


def _made_up_recording(
    t_us: npt.NDArray[np.int64] | None = None,
    x: npt.NDArray[np.int16] | None = None,
    y: npt.NDArray[np.int16] | None = None,
    polarity: npt.NDArray[np.int8] | None = None,
    mean_frame: npt.NDArray[np.float64] | None = None,
    noted_period_ms: float = 0.0,
    noted_peak_to_peak_mv: float = 0.0,
) -> Recording:
    """Return a Recording of the given made-up events and values.

    Each value left out is zeros: one event at time 0 when the times are left
    out, and otherwise one entry per event. The sensor size is SENSOR_SIZE.
    """
    if t_us is None:
        t_us = np.zeros(1, dtype=np.int64)
    n_events = len(t_us)
    width, height = SENSOR_SIZE

    return Recording(
        name="made_up",
        t=t_us,
        x=np.zeros(n_events, dtype=np.int16) if x is None else x,
        y=np.zeros(n_events, dtype=np.int16) if y is None else y,
        polarity=np.zeros(n_events, dtype=np.int8) if polarity is None else polarity,
        sensor_size=SENSOR_SIZE,
        mean_frame=np.zeros((height, width)) if mean_frame is None else mean_frame,
        noted_period_ms=noted_period_ms,
        noted_peak_to_peak_mv=noted_peak_to_peak_mv,
    )


@pytest.fixture
def sensor_size() -> tuple[int, int]:
    """Return the made-up recordings' sensor width and height in pixels."""
    return SENSOR_SIZE


@pytest.fixture
def made_up_recording() -> Callable[..., Recording]:
    """Return the function that builds a Recording from made-up events and values."""
    return _made_up_recording

"""Fixtures shared by the test files: pytest passes each one to a test that names it."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from speckle_tracking.recordings import Recording

SENSOR_SIZE = (346, 260)  # width, height in pixels, as on the DAVIS346c
DURATION_US = 4_500_000  # µs, about as long as the real recordings
N_CANDIDATE_EVENTS = 200_000


def _vibration_event_times_us(
    period_ms: float, turning_point_ms: float, seed: int
) -> npt.NDArray[np.int64]:
    """Return made-up event times in µs of a vibrating plate, over DURATION_US.

    The event rate follows the plate's speed: candidate times are drawn
    uniformly, and each one is kept with a probability of
    |sin(2 pi (t - t_turn) / T)|, the plate's speed relative to its highest, so
    the rate falls to 0 at each turning point.

    Parameters
    ----------
    period_ms — the vibration period T in ms.
    turning_point_ms — the time t_turn in ms of a turning point.
    seed — the seed of the random numbers, so every run gives the same events.
    """
    rng = np.random.default_rng(seed)
    candidates_us = np.sort(rng.integers(0, DURATION_US, N_CANDIDATE_EVENTS))
    candidates_ms = candidates_us / 1e3  # ms

    cycle_angles = 2 * np.pi * (candidates_ms - turning_point_ms) / period_ms
    keep_probabilities = np.abs(np.sin(cycle_angles))
    kept_us = candidates_us[rng.random(N_CANDIDATE_EVENTS) < keep_probabilities]

    # Recording.t counts from the first event, so the first event is at 0.
    return np.concatenate(([0], kept_us)).astype(np.int64)


def _made_up_recording(
    t_us: npt.NDArray[np.int64] | None = None,
    x: npt.NDArray[np.int16] | None = None,
    y: npt.NDArray[np.int16] | None = None,
    polarity: npt.NDArray[np.int8] | None = None,
    mean_frame: npt.NDArray[np.float64] | None = None,
    noted_period_ms: float = 0.0,
    noted_peak_to_peak_mv: float = 0.0,
    name: str = "made_up",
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
        name=name,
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
def vibration_event_times_us() -> Callable[[float, float, int], npt.NDArray[np.int64]]:
    """Return the function that makes event times of a vibrating plate."""
    return _vibration_event_times_us


@pytest.fixture
def made_up_recording() -> Callable[..., Recording]:
    """Return the function that builds a Recording from made-up events and values."""
    return _made_up_recording

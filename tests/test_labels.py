"""Tests of the sine-wave labels in labels.py on made-up events with a known answer.

The made-up events come from a plate that vibrates with a known period and first
turning point. The event rate follows the plate's speed, |sin|, so the rate peaks
where the plate moves fastest and falls to 0 at each turning point.
"""

import numpy as np
import numpy.typing as npt

from speckle_tracking.labels import (
    SineLabel,
    estimate_period_ms,
    estimate_turning_point_ms,
    make_sine_label,
)
from speckle_tracking.recordings import Recording

PERIOD_MS = 50.0  # ms
NOTED_PERIOD_MS = 51.0  # ms, 2 percent off, as a period read by eye could be
TURNING_POINT_MS = 12.0  # ms, within the first half period
NOTED_PEAK_TO_PEAK_MV = 224.0  # mV
DURATION_US = 4_500_000  # µs, about as long as the real recordings
N_CANDIDATE_EVENTS = 200_000
SEED = 0

# About four times the standard deviation of each estimate over 50 random seeds.
PERIOD_TOLERANCE_MS = 0.005  # ms
TURNING_POINT_TOLERANCE_MS = 0.25  # ms


def _vibration_event_times_us() -> npt.NDArray[np.int64]:
    """Return made-up event times in µs, with a rate that follows the plate's speed.

    Candidate times are drawn uniformly, and each one is kept with a probability
    of |sin(2 pi (t - t_turn) / T)|, the plate's speed relative to its highest.
    """
    rng = np.random.default_rng(SEED)
    candidates_us = np.sort(rng.integers(0, DURATION_US, N_CANDIDATE_EVENTS))
    candidates_ms = candidates_us / 1e3  # ms

    cycle_angles = 2 * np.pi * (candidates_ms - TURNING_POINT_MS) / PERIOD_MS
    keep_probabilities = np.abs(np.sin(cycle_angles))
    kept_us = candidates_us[rng.random(N_CANDIDATE_EVENTS) < keep_probabilities]

    # Recording.t counts from the first event, so the first event is at 0.
    return np.concatenate(([0], kept_us)).astype(np.int64)


def _made_up_recording(
    t_us: npt.NDArray[np.int64], noted_period_ms: float, noted_peak_to_peak_mv: float
) -> Recording:
    """Return a Recording with the given event times and noted values.

    The pixels, polarities and mean frame are zeros, since the label uses only
    the event times and the noted values.
    """
    n_events = len(t_us)
    return Recording(
        name="made_up",
        t=t_us,
        x=np.zeros(n_events, dtype=np.int16),
        y=np.zeros(n_events, dtype=np.int16),
        polarity=np.zeros(n_events, dtype=np.int8),
        sensor_size=(346, 260),
        mean_frame=np.zeros((260, 346)),
        noted_period_ms=noted_period_ms,
        noted_peak_to_peak_mv=noted_peak_to_peak_mv,
    )


def test_displacement_peaks_where_the_sine_argument_is_half_pi() -> None:
    """A label with phase 0 is 0 at time 0 and +A a quarter period later."""
    label = SineLabel(f=20.0, A=0.1, phi=0.0)
    quarter_period_us = 12_500  # µs, a quarter of 1 / 20 Hz

    displacements = label.displacement(np.array([0, quarter_period_us]))

    assert np.allclose(displacements, [0.0, label.A])


def test_estimate_period_ms_corrects_the_noted_period() -> None:
    """The period found in the events is the true one, not the noted one."""
    t_ms = _vibration_event_times_us() / 1e3  # ms

    period_ms = estimate_period_ms(t_ms, NOTED_PERIOD_MS)

    assert abs(period_ms - PERIOD_MS) <= PERIOD_TOLERANCE_MS


def test_estimate_turning_point_ms_finds_the_lowest_event_rate() -> None:
    """The turning point found in the events is the true first turning point."""
    t_ms = _vibration_event_times_us() / 1e3  # ms

    turning_point_ms = estimate_turning_point_ms(t_ms, PERIOD_MS)

    assert 0 <= turning_point_ms < PERIOD_MS / 2
    assert abs(turning_point_ms - TURNING_POINT_MS) <= TURNING_POINT_TOLERANCE_MS


def test_make_sine_label_is_plus_A_at_the_first_turning_point() -> None:
    """The label has f = 1/T, A from the noted voltage, and +A at the turning point."""
    recording = _made_up_recording(
        _vibration_event_times_us(), NOTED_PERIOD_MS, NOTED_PEAK_TO_PEAK_MV
    )
    turning_point_us = np.array([int(TURNING_POINT_MS * 1e3)])  # µs

    label = make_sine_label(recording)

    period_from_label_ms = 1e3 / label.f  # ms
    assert abs(period_from_label_ms - PERIOD_MS) <= PERIOD_TOLERANCE_MS
    # The distance sensor gives 1 V per mm, and A is half the peak-to-peak value.
    assert np.isclose(label.A, NOTED_PEAK_TO_PEAK_MV / 2 * 1e-3)
    assert np.allclose(label.displacement(turning_point_us), label.A, rtol=1e-3)


def test_make_sine_label_is_zero_for_the_still_plate() -> None:
    """A recording with a noted period of 0, the still plate, gets a label of 0."""
    recording = _made_up_recording(_vibration_event_times_us(), 0.0, 0.0)

    label = make_sine_label(recording)

    assert np.all(label.displacement(recording.t) == 0)

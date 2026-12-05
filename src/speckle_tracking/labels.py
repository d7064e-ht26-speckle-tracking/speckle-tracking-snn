"""Sine-wave displacement labels calculated from a recording's events.

A steady vibration moves the plate as d(t) = A sin(2 pi f t + phi) around its rest
position. The frequency f and the phase phi come from the events, and the amplitude
A from half the distance sensor's peak-to-peak voltage noted in the filename.

The events give the turning points but not which of the two is the positive one.
In each half cycle, one part of the plate gets brighter while another gets darker,
in the same pattern in every recording, so a recording's sign is matched to a
reference recording's by correlating the two patterns.

Public API
----------
SineLabel — the frequency, amplitude and phase of one recording's sine wave.
make_sine_label — the SineLabel of one recording.
estimate_period_ms — the vibration period at which the event rate repeats best.
estimate_turning_point_ms — the time of the first turning point, where the
    event rate is lowest.
match_sign — a recording's label, flipped if needed to agree with a reference.
compare_with_reference — the correlation of a recording's brightness pattern with
    a reference's.
half_cycle_map — where the plate gets brighter or darker as the label falls.
"""

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from speckle_tracking.alignment import event_image, overlap
from speckle_tracking.recordings import Recording

# The distance sensor gives 1 V per mm, so 0.001 mm per mV.
_SENSOR_MM_PER_MV = 1e-3

# The period search covers the noted period plus or minus 4 percent.
_PERIOD_SEARCH_RANGE = 0.04
_PERIOD_SEARCH_STEPS = 1601


@dataclass(frozen=True)
class SineLabel:
    """The sine wave d(t) = A sin(2 pi f t + phi) that labels one recording.

    Attributes
    ----------
    f — the vibration frequency in Hz.
    A — the displacement amplitude in mm.
    phi — the phase in radians, at the recording's first event.
    """

    f: float
    A: float
    phi: float

    def displacement(self, t: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """Return the displacement d(t) in mm at the given times.

        Parameters
        ----------
        t — times in microseconds since the recording's first event, as in
            Recording.t.
        """
        t_seconds = t * 1e-6  # s
        return self.A * np.sin(2 * np.pi * self.f * t_seconds + self.phi)


def estimate_period_ms(t_ms: npt.NDArray[np.float64], noted_period_ms: float) -> float:
    """Return the vibration period in ms at which the event rate repeats best.

    The event rate peaks twice per vibration cycle, when the plate moves fastest,
    so each candidate period is scored by the event rate's Fourier component at
    twice the candidate's frequency.

    Parameters
    ----------
    t_ms — event times in ms since the recording's first event.
    noted_period_ms — the period noted in the filename, the center of the search.
    """
    rate, edges = np.histogram(t_ms, np.arange(0, t_ms[-1], 1.0))
    bin_starts_ms = edges[:-1]

    periods_ms = noted_period_ms * np.linspace(
        1 - _PERIOD_SEARCH_RANGE, 1 + _PERIOD_SEARCH_RANGE, _PERIOD_SEARCH_STEPS
    )
    waves = np.exp(-4j * np.pi * bin_starts_ms / periods_ms[:, None])
    scores = np.abs(waves @ (rate - rate.mean()))

    return float(periods_ms[np.argmax(scores)])


def estimate_turning_point_ms(t_ms: npt.NDArray[np.float64], period_ms: float) -> float:
    """Return the time in ms of the first turning point, where the rate is lowest.

    The angle of the event rate's component at twice the vibration frequency,
    averaged over all events, gives the time of the highest rate in each half
    cycle; the lowest rate, at the turning point, is a quarter period later.

    Parameters
    ----------
    t_ms — event times in ms since the recording's first event.
    period_ms — the vibration period in ms.

    Returns
    -------
    A time between 0 and half the period, in ms since the first event.
    """
    angles = 4 * np.pi * t_ms / period_ms
    peak_angle = np.angle(np.exp(1j * angles).mean())

    return float((peak_angle + np.pi) / (4 * np.pi) * period_ms)


def make_sine_label(recording: Recording) -> SineLabel:
    """Return a recording's sine-wave label, positive at the first turning point.

    Which turning point is the positive one is not yet matched across recordings.
    A recording of the still plate, with a noted period of 0, gets a label of 0.
    """
    if recording.noted_period_ms == 0:
        return SineLabel(f=0.0, A=0.0, phi=0.0)

    t_ms = recording.t.astype(np.float64) / 1e3  # ms
    period_ms = estimate_period_ms(t_ms, recording.noted_period_ms)
    turning_point_ms = estimate_turning_point_ms(t_ms, period_ms)

    f = 1e3 / period_ms  # Hz
    A = recording.noted_peak_to_peak_mv / 2 * _SENSOR_MM_PER_MV
    # The sine wave peaks where its argument is pi/2, here at the turning point.
    phi = np.pi / 2 - 2 * np.pi * f * turning_point_ms * 1e-3

    return SineLabel(f=f, A=A, phi=float(phi))


def half_cycle_map(recording: Recording, label: SineLabel) -> npt.NDArray[np.float64]:
    """Return where the plate gets brighter (positive) or darker as the label falls.

    Each ON event counts +1 and each OFF event -1 while the label d(t) falls, and
    the opposite while it rises, so the map is the brightness change over the
    falling half cycle minus that over the rising one, smoothed.
    """
    t_seconds = recording.t * 1e-6  # s
    is_falling = np.cos(2 * np.pi * label.f * t_seconds + label.phi) < 0
    brightness_sign = np.where(recording.polarity == 1, 1.0, -1.0)
    weights = np.where(is_falling, brightness_sign, -brightness_sign)

    return event_image(recording, weights)


def compare_with_reference(
    recording: Recording,
    label: SineLabel,
    reference_map: npt.NDArray[np.float64],
    shift: tuple[int, int],
) -> float:
    """Return the correlation of a recording's half_cycle_map with a reference's.

    The correlation is taken where the two maps overlap at the camera shift; it is
    positive when the recording's label falls in the same direction of motion as
    the reference's.

    Parameters
    ----------
    recording — the recording whose pattern is compared.
    label — the recording's sine-wave label from make_sine_label.
    reference_map — the reference's half_cycle_map, under the reference's own
        make_sine_label.
    shift — the rows and columns by which the recording is shifted from the
        reference, from alignment.estimate_camera_shift.
    """
    pattern, reference_pattern = overlap(
        half_cycle_map(recording, label), reference_map, shift
    )
    correlation = np.corrcoef(pattern.ravel(), reference_pattern.ravel())[0, 1]

    return float(correlation)


def match_sign(
    label: SineLabel,
    recording: Recording,
    reference_map: npt.NDArray[np.float64],
    shift: tuple[int, int],
) -> SineLabel:
    """Return the label, with its sign flipped if its pattern opposes the reference's.

    Flipping the sign adds pi to the phase phi. A label of the still plate, with an
    amplitude of 0, is returned unchanged. The reference_map and shift are as in
    compare_with_reference.
    """
    if label.A == 0:
        return label

    correlation = compare_with_reference(recording, label, reference_map, shift)
    if correlation >= 0:
        return label

    return replace(label, phi=label.phi + np.pi)

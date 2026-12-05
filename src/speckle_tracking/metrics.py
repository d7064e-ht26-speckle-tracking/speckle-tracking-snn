"""Measures of how well an SNN's output tracks the sine-wave displacement label.

The amplitude and phase of the output are those of the sine wave, at the label's
known frequency, that fits the output best in the least-squares sense:
output(t) ~ a sin(2 pi f t) + b cos(2 pi f t) + c, which is a sine wave of
amplitude A_fit = sqrt(a^2 + b^2) and phase phi_fit = atan2(b, a), plus an offset c.
The fit needs no evenly spaced samples, so time steps left out of the output, such
as each window's warm-up, need no special handling.

Public API
----------
rmse — the root-mean-square error of a displacement in mm.
fit_sine — the amplitude and phase of the best-fitting sine wave at a frequency.
amplitude_and_phase_error — how far the output's amplitude and phase are from
    the label's.
"""

import numpy as np
import numpy.typing as npt

from speckle_tracking.labels import SineLabel


def rmse(
    predicted: npt.NDArray[np.floating], target: npt.NDArray[np.floating]
) -> float:
    """Return the root-mean-square error, in the unit of the inputs."""
    return float(np.sqrt(np.mean((predicted - target) ** 2)))


def fit_sine(
    t: npt.NDArray[np.int64], values: npt.NDArray[np.floating], f: float
) -> tuple[float, float]:
    """Return the amplitude and phase of the sine wave at f that fits values best.

    Parameters
    ----------
    t — the times of the values in microseconds since the recording's first event.
    values — the values to fit, such as the model's displacement in mm.
    f — the frequency of the sine wave in Hz.

    Returns
    -------
    The amplitude A_fit, in the unit of values, and the phase phi_fit in radians,
    such that values ~ A_fit sin(2 pi f t + phi_fit) plus a constant offset.
    """
    t_seconds = t * 1e-6  # s
    angle = 2 * np.pi * f * t_seconds
    columns = np.column_stack([np.sin(angle), np.cos(angle), np.ones_like(angle)])
    (a, b, _), *_ = np.linalg.lstsq(columns, values, rcond=None)

    A_fit = float(np.hypot(a, b))
    phi_fit = float(np.arctan2(b, a))
    return A_fit, phi_fit


def amplitude_and_phase_error(
    t: npt.NDArray[np.int64], predicted: npt.NDArray[np.floating], label: SineLabel
) -> tuple[float, float]:
    """Return the output's amplitude error in mm and phase lag in degrees.

    Parameters
    ----------
    t — the times of the outputs in microseconds since the recording's first event.
    predicted — the model's displacement in mm at those times.
    label — the recording's sine-wave label, with its sign matched.

    Returns
    -------
    The fitted amplitude minus the label's amplitude A, in mm; and the phase lag,
    the label's phase phi minus the fitted phase, between -180 and 180 degrees,
    positive when the output lags behind the label.
    """
    if label.A == 0:
        raise ValueError("A label of the still plate has no phase to compare with")

    A_fit, phi_fit = fit_sine(t, predicted, label.f)
    lag = np.angle(np.exp(1j * (label.phi - phi_fit)))

    return A_fit - label.A, float(np.degrees(lag))

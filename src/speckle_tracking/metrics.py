"""Measures of how well an SNN's output tracks the sine-wave displacement label.

The amplitude, phase and offset of the output are those of the sine wave, at the
label's known frequency, that fits the output best in the least-squares sense:
output(t) ~ a sin(2 pi f t) + b cos(2 pi f t) + c, which is a sine wave of
amplitude A_fit = sqrt(a^2 + b^2) and phase phi_fit = atan2(b, a), plus an offset c.
What the fit leaves over is the noise. The fit needs no evenly spaced samples, so
time steps left out of the output, such as each window's warm-up, need no special
handling.

Public API
----------
rmse — the root-mean-square error of a displacement in mm.
SineFit — the best-fitting sine wave and offset, and the noise left over.
fit_sine — fit a sine wave and an offset to values at a known frequency.
SineFitErrors — how far the fitted sine wave is from the label, and the noise.
sine_fit_errors — the amplitude error, phase lag, offset and noise of an output.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from speckle_tracking.labels import SineLabel


def rmse(
    predicted: npt.NDArray[np.floating], target: npt.NDArray[np.floating]
) -> float:
    """Return the root-mean-square error, in the unit of the inputs."""
    return float(np.sqrt(np.mean((predicted - target) ** 2)))


@dataclass(frozen=True)
class SineFit:
    """The best-fitting sine wave and offset at a known frequency, and the noise.

    Attributes
    ----------
    A_fit — the sine wave's amplitude, in the unit of the fitted values.
    phi_fit — the sine wave's phase in radians, so that the values are about
        A_fit sin(2 pi f t + phi_fit) + c.
    c — the constant offset, in the unit of the fitted values.
    noise — the standard deviation of the values minus the fitted sine wave and
        offset, in the unit of the fitted values.
    """

    A_fit: float
    phi_fit: float
    c: float
    noise: float


def fit_sine(
    t: npt.NDArray[np.int64], values: npt.NDArray[np.floating], f: float
) -> SineFit:
    """Fit a sine wave at f and a constant offset to values by least squares.

    Parameters
    ----------
    t — the times of the values in microseconds since the recording's first event.
    values — the values to fit, such as the model's displacement in mm.
    f — the frequency of the sine wave in Hz.
    """
    t_seconds = t * 1e-6  # s
    angle = 2 * np.pi * f * t_seconds
    columns = np.column_stack([np.sin(angle), np.cos(angle), np.ones_like(angle)])
    coefficients, *_ = np.linalg.lstsq(columns, values, rcond=None)
    a, b, c = coefficients

    fitted = columns @ coefficients
    return SineFit(
        A_fit=float(np.hypot(a, b)),
        phi_fit=float(np.arctan2(b, a)),
        c=float(c),
        noise=float(np.std(values - fitted)),
    )


@dataclass(frozen=True)
class SineFitErrors:
    """How far the sine wave fitted to an output is from the label, and the noise.

    Attributes
    ----------
    amplitude_error — the fitted amplitude minus the label's amplitude A, in mm.
    lag_deg — the label's phase phi minus the fitted phase, between -180 and 180
        degrees, positive when the output lags behind the label.
    lag_ms — the same lag as a delay in ms, at the label's frequency.
    offset — the fitted offset c in mm, positive when the output is too high,
        since the label's sine wave has no offset.
    noise — the standard deviation of the output around the fitted sine wave and
        offset, in mm.
    """

    amplitude_error: float
    lag_deg: float
    lag_ms: float
    offset: float
    noise: float


def sine_fit_errors(
    t: npt.NDArray[np.int64], predicted: npt.NDArray[np.floating], label: SineLabel
) -> SineFitErrors:
    """Return the output's amplitude error, phase lag, offset and noise.

    Raises ValueError for a still plate's label, which has no phase to compare with.

    Parameters
    ----------
    t — the times of the outputs in microseconds since the recording's first event.
    predicted — the model's displacement in mm at those times.
    label — the recording's sine-wave label, with its sign matched.
    """
    if label.A == 0:
        raise ValueError("A label of the still plate has no phase to compare with")

    fit = fit_sine(t, predicted, label.f)
    lag = float(np.angle(np.exp(1j * (label.phi - fit.phi_fit))))  # rad
    period_ms = 1e3 / label.f

    return SineFitErrors(
        amplitude_error=fit.A_fit - label.A,
        lag_deg=float(np.degrees(lag)),
        lag_ms=lag / (2 * np.pi) * period_ms,
        offset=fit.c,
        noise=fit.noise,
    )

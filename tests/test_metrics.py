"""Tests of the tracking metrics in metrics.py, on made-up outputs with known errors.

The outputs are sampled as a trained model's are evaluated: at the time steps of
consecutive windows, with each window's warm-up left out, so the times have gaps.
"""

import numpy as np
import numpy.typing as npt
import pytest

from speckle_tracking.labels import SineLabel
from speckle_tracking.metrics import fit_sine, rmse, sine_fit_errors

STEP_US = 1_000  # µs per time step
WINDOWS = 10
WINDOW_STEPS = 200
WARMUP_STEPS = 50
# A label like a real recording's, with a phase outside ±pi as make_sine_label gives.
LABEL = SineLabel(f=20.5, A=0.112, phi=4.37)  # Hz, mm, rad
SCALE = 0.8  # the made-up output's amplitude relative to the label's
LAG_DEG = 20.0  # degrees the made-up output lags behind the label
OFFSET_MM = 0.010  # mm the made-up output is shifted up by
NOISE_MM = 0.020  # mm, the standard deviation of the made-up output's noise
SEED = 0


def _evaluated_times_us() -> npt.NDArray[np.int64]:
    """Return the end times in µs of every window's time steps after its warm-up."""
    step_ends_us = STEP_US * np.arange(1, WINDOWS * WINDOW_STEPS + 1)
    windows_us = step_ends_us.reshape(WINDOWS, WINDOW_STEPS)
    return windows_us[:, WARMUP_STEPS:].ravel()


def test_rmse_of_a_constant_offset_is_the_offset() -> None:
    """The RMSE is 0 for the label itself and the offset for a shifted label."""
    label_values = LABEL.displacement(_evaluated_times_us())

    assert rmse(label_values, label_values) == 0
    assert np.isclose(rmse(label_values + OFFSET_MM, label_values), OFFSET_MM)


def test_fit_sine_recovers_the_label() -> None:
    """Fitting the label gives back its amplitude, its phase within 2 pi, and 0s."""
    t = _evaluated_times_us()

    fit = fit_sine(t, LABEL.displacement(t), LABEL.f)

    assert np.isclose(fit.A_fit, LABEL.A)
    assert np.isclose(np.cos(fit.phi_fit - LABEL.phi), 1)
    assert np.isclose(fit.c, 0, atol=1e-9)
    assert np.isclose(fit.noise, 0, atol=1e-9)


def test_the_label_itself_has_no_errors() -> None:
    """An output equal to the label gives 0 for every error."""
    t = _evaluated_times_us()

    errors = sine_fit_errors(t, LABEL.displacement(t), LABEL)

    assert np.isclose(errors.amplitude_error, 0, atol=1e-9)
    assert np.isclose(errors.lag_deg, 0, atol=1e-6)
    assert np.isclose(errors.lag_ms, 0, atol=1e-6)
    assert np.isclose(errors.offset, 0, atol=1e-9)
    assert np.isclose(errors.noise, 0, atol=1e-9)


def test_sine_fit_errors_of_a_known_output() -> None:
    """A smaller, lagging, offset and noisy output gives back each of its errors."""
    t = _evaluated_times_us()
    lagging_label = SineLabel(
        f=LABEL.f, A=SCALE * LABEL.A, phi=LABEL.phi - np.radians(LAG_DEG)
    )
    noise = np.random.default_rng(SEED).normal(0, NOISE_MM, len(t))
    made_up_output = lagging_label.displacement(t) + OFFSET_MM + noise
    lag_ms = LAG_DEG / 360 / LABEL.f * 1e3
    # Four standard errors of the fitted sine and cosine coefficients, in mm.
    coefficient_tolerance = 4 * NOISE_MM * np.sqrt(2 / len(t))
    lag_tolerance_deg = np.degrees(coefficient_tolerance / (SCALE * LABEL.A))

    errors = sine_fit_errors(t, made_up_output, LABEL)

    assert np.isclose(
        errors.amplitude_error, (SCALE - 1) * LABEL.A, atol=coefficient_tolerance
    )
    assert np.isclose(errors.lag_deg, LAG_DEG, atol=lag_tolerance_deg)
    assert np.isclose(
        errors.lag_ms, lag_ms, atol=lag_tolerance_deg / 360 / LABEL.f * 1e3
    )
    assert np.isclose(errors.offset, OFFSET_MM, atol=coefficient_tolerance)
    assert np.isclose(errors.noise, NOISE_MM, rtol=0.05)


def test_a_still_plate_label_is_refused() -> None:
    """A label with an amplitude of 0 has no phase, so it raises a ValueError."""
    t = _evaluated_times_us()
    still_label = SineLabel(f=0.0, A=0.0, phi=0.0)

    with pytest.raises(ValueError, match="still plate"):
        sine_fit_errors(t, LABEL.displacement(t), still_label)

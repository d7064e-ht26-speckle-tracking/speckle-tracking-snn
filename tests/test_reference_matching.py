"""Tests of matching a recording to a reference in reference_matching.py.

The camera-shift tests use a made-up mean frame: smoothed random noise, which has
features at many places to match. The sign tests use made-up events with a
brightness pattern: on the left half of the sensor, events are ON while the
label falls and OFF while it rises, and on the right half the opposite. Under
that label the half-cycle map is positive on the left and negative on the right,
and under the label with its sign flipped the map is the negative of that.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest
from scipy.ndimage import gaussian_filter

from speckle_tracking.labels import SineLabel
from speckle_tracking.recordings import Recording
from speckle_tracking.reference_matching import (
    compare_with_reference,
    estimate_camera_shift,
    event_image,
    half_cycle_map,
    match_sign,
    overlap,
)

SEED = 0
KNOWN_SHIFT = (-7, 12)  # rows, columns
FRAME_SMOOTHING_PX = 4  # pixels, so the noise has features a few pixels wide
N_EVENTS = 200_000
DURATION_US = 1_000_000  # µs
LABEL = SineLabel(f=20.0, A=0.1, phi=0.3)


def _made_up_mean_frame(sensor_size: tuple[int, int]) -> npt.NDArray[np.float64]:
    """Return smoothed random noise of the sensor's size, rows by columns."""
    width, height = sensor_size
    rng = np.random.default_rng(SEED)
    return gaussian_filter(rng.normal(size=(height, width)), FRAME_SMOOTHING_PX)


def _random_events(
    sensor_size: tuple[int, int],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int16], npt.NDArray[np.int16]]:
    """Return made-up event times in µs, columns and rows, uniform over the sensor."""
    width, height = sensor_size
    rng = np.random.default_rng(SEED)
    t_us = np.sort(rng.integers(0, DURATION_US, N_EVENTS))
    x = rng.integers(0, width, N_EVENTS).astype(np.int16)
    y = rng.integers(0, height, N_EVENTS).astype(np.int16)
    return t_us, x, y


@pytest.fixture
def patterned_recording(
    made_up_recording: Callable[..., Recording], sensor_size: tuple[int, int]
) -> Recording:
    """Return made-up events with the brightness pattern under LABEL."""
    t_us, x, y = _random_events(sensor_size)
    width, _ = sensor_size

    # d(t) = A sin(2 pi f t + phi) falls where its derivative, a cosine, is negative.
    t_seconds = t_us * 1e-6  # s
    is_falling = np.cos(2 * np.pi * LABEL.f * t_seconds + LABEL.phi) < 0
    is_left = x < width // 2
    is_on = is_falling == is_left
    polarity = is_on.astype(np.int8)

    return made_up_recording(t_us=t_us, x=x, y=y, polarity=polarity)


@pytest.fixture
def patternless_recording(
    made_up_recording: Callable[..., Recording], sensor_size: tuple[int, int]
) -> Recording:
    """Return made-up events whose polarities are random, so with no pattern."""
    t_us, x, y = _random_events(sensor_size)
    rng = np.random.default_rng(SEED + 1)
    polarity = rng.integers(0, 2, N_EVENTS).astype(np.int8)

    return made_up_recording(t_us=t_us, x=x, y=y, polarity=polarity)


def test_estimate_camera_shift_finds_a_known_shift(
    made_up_recording: Callable[..., Recording], sensor_size: tuple[int, int]
) -> None:
    """A mean frame moved by a known shift is found shifted by exactly that."""
    frame = _made_up_mean_frame(sensor_size)
    moved_frame = np.roll(frame, KNOWN_SHIFT, axis=(0, 1))
    reference = made_up_recording(mean_frame=frame)
    recording = made_up_recording(mean_frame=moved_frame)

    shift = estimate_camera_shift(recording, reference)

    assert shift == KNOWN_SHIFT


def test_overlap_returns_the_same_scene_from_both_images(
    sensor_size: tuple[int, int],
) -> None:
    """At the shift an image was moved by, the two parts are equal pixel by pixel."""
    frame = _made_up_mean_frame(sensor_size)
    moved_frame = np.roll(frame, KNOWN_SHIFT, axis=(0, 1))

    moved_part, frame_part = overlap(moved_frame, frame, KNOWN_SHIFT)

    assert np.array_equal(moved_part, frame_part)


def test_event_image_keeps_the_sum_of_the_weights(
    patterned_recording: Recording,
) -> None:
    """Smoothing spreads the weights out, so a weight of 1 per event sums to N."""
    weights = np.ones(N_EVENTS)

    image = event_image(patterned_recording, weights)

    assert np.isclose(image.sum(), N_EVENTS)


def test_half_cycle_map_is_negated_by_a_flipped_label(
    patterned_recording: Recording,
) -> None:
    """Adding pi to the phase swaps the falling and rising halves of the cycle."""
    flipped_label = replace(LABEL, phi=LABEL.phi + np.pi)

    label_map = half_cycle_map(patterned_recording, LABEL)
    flipped_map = half_cycle_map(patterned_recording, flipped_label)

    assert np.allclose(flipped_map, -label_map)


def test_compare_with_reference_gives_1_for_the_recording_itself(
    patterned_recording: Recording,
) -> None:
    """A recording's map correlates perfectly with itself at no shift."""
    own_map = half_cycle_map(patterned_recording, LABEL)

    correlation = compare_with_reference(patterned_recording, LABEL, own_map, (0, 0))

    assert np.isclose(correlation, 1)


def test_match_sign_flips_only_a_label_that_opposes_the_reference(
    patterned_recording: Recording,
) -> None:
    """An agreeing label is kept; an opposing one gets pi added to its phase only."""
    reference_map = half_cycle_map(patterned_recording, LABEL)
    flipped_label = replace(LABEL, phi=LABEL.phi + np.pi)

    kept_label = match_sign(LABEL, patterned_recording, reference_map, (0, 0))
    matched_label = match_sign(
        flipped_label, patterned_recording, reference_map, (0, 0)
    )

    assert kept_label == LABEL
    assert np.isclose(matched_label.phi - flipped_label.phi, np.pi)
    assert (matched_label.f, matched_label.A) == (LABEL.f, LABEL.A)


def test_match_sign_refuses_a_recording_without_the_pattern(
    patterned_recording: Recording, patternless_recording: Recording
) -> None:
    """Events with random polarities correlate too weakly to show a sign."""
    reference_map = half_cycle_map(patterned_recording, LABEL)

    with pytest.raises(ValueError, match="too weakly"):
        match_sign(LABEL, patternless_recording, reference_map, (0, 0))


def test_match_sign_keeps_the_still_plates_zero_label(
    patterned_recording: Recording,
) -> None:
    """The still plate's label, with an amplitude of 0, has no sign to match."""
    reference_map = half_cycle_map(patterned_recording, LABEL)
    still_label = SineLabel(f=0.0, A=0.0, phi=0.0)

    matched_label = match_sign(still_label, patterned_recording, reference_map, (0, 0))

    assert matched_label == still_label

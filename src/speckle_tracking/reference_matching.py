"""Matching a recording to the reference recording, in position and in sign.

The camera was moved between recordings, so the plate is at different pixels in
different recordings. The shift between two recordings is found by
cross-correlating their smoothed images of all events, which show where the plate
is.

The events give a recording's turning points but not which of the two is the
positive one. In each half cycle, one part of the plate gets brighter while
another gets darker, in the same pattern in every recording, so a recording's
sign is matched to the reference's by correlating the two patterns where they
overlap at the camera shift.

Public API
----------
event_image — the smoothed sum of event weights at each pixel.
estimate_camera_shift — the shift of a recording's image from a reference's.
overlap — the parts of two images that show the same scene at a given shift.
half_cycle_map — where the plate gets brighter or darker as the label falls.
compare_with_reference — the correlation of a recording's brightness pattern with
    a reference's.
match_sign — a recording's label, flipped if needed to agree with a reference.
"""

from dataclasses import replace

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate

from speckle_tracking.labels import SineLabel
from speckle_tracking.recordings import Recording

# Smoothing wider than the speckle grains, so the broad brightness pattern remains.
_SMOOTHING_PX = 12  # pixels


def event_image(
    recording: Recording, weights: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the smoothed sum of the event weights at each pixel, rows by columns.

    Parameters
    ----------
    recording — the recording whose events are summed.
    weights — one weight per event, such as 1 for every event.
    """
    width, height = recording.sensor_size
    image = np.zeros((height, width))
    np.add.at(image, (recording.y, recording.x), weights)
    return gaussian_filter(image, _SMOOTHING_PX)


def estimate_camera_shift(
    recording: Recording, reference: Recording
) -> tuple[int, int]:
    """Return the rows and columns by which a recording is shifted from a reference.

    A pixel at (y, x) in the reference shows the same scene as the pixel at
    (y + rows, x + columns) in the recording.
    """
    image = event_image(recording, np.ones(len(recording.t)))
    reference_image = event_image(reference, np.ones(len(reference.t)))

    similarity = correlate(
        image - image.mean(), reference_image - reference_image.mean(), method="fft"
    )
    peak_row, peak_column = np.unravel_index(np.argmax(similarity), similarity.shape)
    rows = int(peak_row) - (reference_image.shape[0] - 1)
    columns = int(peak_column) - (reference_image.shape[1] - 1)

    return rows, columns


def overlap(
    image: npt.NDArray[np.float64],
    reference_image: npt.NDArray[np.float64],
    shift: tuple[int, int],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the parts of an image and a reference image that show the same scene.

    Parameters
    ----------
    image — an image of the recording, rows by columns.
    reference_image — an image of the reference, of the same size.
    shift — the rows and columns from estimate_camera_shift.
    """
    rows, columns = shift
    height, width = image.shape
    image_part = image[
        max(rows, 0) : height + min(rows, 0), max(columns, 0) : width + min(columns, 0)
    ]
    reference_part = reference_image[
        max(-rows, 0) : height - max(rows, 0),
        max(-columns, 0) : width - max(columns, 0),
    ]
    return image_part, reference_part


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
        reference, from estimate_camera_shift.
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

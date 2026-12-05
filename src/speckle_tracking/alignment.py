"""Lining up recordings made with the camera in different positions.

The camera was moved between recordings, so the plate is at different pixels in
different recordings. The shift between two recordings is found by
cross-correlating their smoothed images of all events, which show where the plate
is.

Public API
----------
event_image — the smoothed sum of event weights at each pixel.
estimate_camera_shift — the shift of a recording's image from a reference's.
overlap — the parts of two images that show the same scene at a given shift.
"""

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate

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

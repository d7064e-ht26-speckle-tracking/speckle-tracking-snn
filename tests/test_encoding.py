"""Tests of turning a recording into event-count frames in encoding.py.

The frame tests use a few hand-placed events in a small crop, so where each event
must be counted can be written out: CROP is 4 rows by 6 columns, and blocks of
2 by 2 pixels make each frame 2 block rows by 3 block columns.
"""

from collections.abc import Callable

import numpy as np
import pytest

from speckle_tracking.encoding import Crop, cut_windows, encode_recording, place_crop
from speckle_tracking.recordings import Recording

CROP = Crop(top=10, left=20, height=4, width=6)
BLOCK_PX = 2  # pixels
STEP_US = 100  # µs

# An event's time in µs, pixel column x, pixel row y, and polarity, 1 for ON.
Event = tuple[int, int, int, int]

# The recording's last event sets its length: three whole steps, as 350 // 100 = 3.
# This event itself, after the end of the third step, is left out of the frames.
LAST_EVENT: Event = (350, 20, 10, 1)


def _recording_of(
    made_up_recording: Callable[..., Recording], events: list[Event]
) -> Recording:
    """Return a made-up Recording of the given events, which are in time order."""
    t_us, x, y, polarity = zip(*events, strict=True)
    return made_up_recording(
        t_us=np.array(t_us, dtype=np.int64),
        x=np.array(x, dtype=np.int16),
        y=np.array(y, dtype=np.int16),
        polarity=np.array(polarity, dtype=np.int8),
    )


def test_place_crop_moves_the_crop_by_the_shift(
    made_up_recording: Callable[..., Recording], sensor_size: tuple[int, int]
) -> None:
    """The crop moves by the shift's rows and columns and keeps its size."""
    recording = made_up_recording()
    sensor_width, _ = sensor_size
    columns_to_right_edge = sensor_width - CROP.left - CROP.width

    crop = place_crop(CROP, (3, -5), recording)
    crop_at_right_edge = place_crop(CROP, (0, columns_to_right_edge), recording)

    assert crop == Crop(top=13, left=15, height=4, width=6)
    assert crop_at_right_edge.left + crop_at_right_edge.width == sensor_width


# Moved to row -1, or to columns 341 to 346 on a sensor whose last column is 345.
@pytest.mark.parametrize("shift", [(-11, 0), (0, 321)])
def test_place_crop_refuses_a_crop_outside_the_sensor(
    made_up_recording: Callable[..., Recording], shift: tuple[int, int]
) -> None:
    """A crop reaching above the top row or past the last column is refused."""
    recording = made_up_recording()

    with pytest.raises(ValueError, match="outside the sensor"):
        place_crop(CROP, shift, recording)


def test_encode_recording_counts_each_event_in_its_step_channel_and_block(
    made_up_recording: Callable[..., Recording],
) -> None:
    """Each event adds 1 at its time step, its channel (OFF 0, ON 1) and its block."""
    events: list[Event] = [
        (50, 20, 10, 1),  # step 0, ON, block row 0, block column 0
        (150, 23, 12, 1),  # step 1, ON, block row 1, block column 1
        (150, 25, 13, 0),  # step 1, OFF, block row 1, block column 2
        (250, 21, 11, 0),  # step 2, OFF, block row 0, block column 0
        LAST_EVENT,
    ]
    expected_frames = np.zeros((3, 2, 2, 3), dtype=np.float32)
    expected_frames[0, 1, 0, 0] = 1
    expected_frames[1, 1, 1, 1] = 1
    expected_frames[1, 0, 1, 2] = 1
    expected_frames[2, 0, 0, 0] = 1

    frames, _ = encode_recording(
        _recording_of(made_up_recording, events), CROP, STEP_US, BLOCK_PX
    )

    assert np.array_equal(frames, expected_frames)


def test_encode_recording_counts_an_event_at_a_step_end_in_the_next_step(
    made_up_recording: Callable[..., Recording],
) -> None:
    """A frame holds only events from before its step's end, when its label is taken."""
    events: list[Event] = [(STEP_US, 20, 10, 1), LAST_EVENT]

    frames, _ = encode_recording(
        _recording_of(made_up_recording, events), CROP, STEP_US, BLOCK_PX
    )

    assert frames[0].sum() == 0
    assert frames[1, 1, 0, 0] == 1


def test_encode_recording_leaves_out_events_outside_the_crop_and_last_step(
    made_up_recording: Callable[..., Recording],
) -> None:
    """Only events inside the crop and within the whole steps are counted."""
    events: list[Event] = [
        (50, 19, 10, 1),  # one column left of the crop
        (50, 26, 10, 1),  # one column right of the crop
        (50, 20, 9, 1),  # one row above the crop
        (50, 20, 14, 1),  # one row below the crop
        (50, 20, 10, 1),  # inside the crop
        LAST_EVENT,
    ]

    frames, step_end_us = encode_recording(
        _recording_of(made_up_recording, events), CROP, STEP_US, BLOCK_PX
    )

    assert frames.sum() == 1
    assert step_end_us.tolist() == [100, 200, 300]


def test_encode_recording_refuses_a_block_size_that_does_not_divide_the_crop(
    made_up_recording: Callable[..., Recording],
) -> None:
    """Blocks of 4 pixels don't divide the crop's 6 columns, so they are refused."""
    recording = _recording_of(made_up_recording, [LAST_EVENT])

    with pytest.raises(ValueError, match="does not divide"):
        encode_recording(recording, CROP, STEP_US, block_px=4)


def test_cut_windows_without_a_length_gives_one_window_of_every_step() -> None:
    """A window length of None keeps all 23 steps, as one window."""
    values_per_pixel = np.arange(23 * 2).reshape(23, 2)

    windows = cut_windows(values_per_pixel, None)

    assert np.array_equal(windows, values_per_pixel[np.newaxis])


def test_cut_windows_cuts_consecutive_windows_and_drops_the_rest() -> None:
    """23 steps in windows of 5 give 4 windows; the last 3 steps are dropped."""
    values = np.arange(23)
    values_per_pixel = np.arange(23 * 2).reshape(23, 2)

    windows = cut_windows(values, 5)
    windows_per_pixel = cut_windows(values_per_pixel, 5)

    assert np.array_equal(windows, np.arange(20).reshape(4, 5))
    assert windows_per_pixel.shape == (4, 5, 2)
    assert np.array_equal(windows_per_pixel[1, 0], values_per_pixel[5])

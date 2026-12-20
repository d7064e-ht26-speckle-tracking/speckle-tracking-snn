"""Tests of reading recordings in recordings.py, on names and small made-up files.

Each made-up .aedat4 file is written with dv-processing into a temporary folder
that pytest makes for the test and deletes afterward.
"""

from pathlib import Path

import dv_processing as dv
import numpy as np
import pytest

from speckle_tracking.recordings import list_recordings, parse_filename, read_recording

SENSOR_SIZE = (346, 260)  # width, height in pixels, as on the DAVIS346c

# The events as time in µs, pixel column x, pixel row y, and True for ON.
EVENTS = [(1000, 1, 2, True), (1500, 345, 259, False), (2500, 0, 0, True)]

# The APS frames as time in µs and one brightness value per color channel.
FRAMES = [(1000, (10, 20, 30)), (2000, (30, 40, 50))]


def _write_made_up_recording(path: Path, with_frames: bool) -> None:
    """Write the made-up EVENTS, and the FRAMES if asked, to an .aedat4 file."""
    config = dv.io.MonoCameraWriter.Config("made_up_camera")
    config.addEventStream(SENSOR_SIZE)
    if with_frames:
        config.addFrameStream(SENSOR_SIZE)
    writer = dv.io.MonoCameraWriter(str(path), config)

    events = dv.EventStore()
    for timestamp_us, x, y, is_on in EVENTS:
        events.push_back(timestamp_us, x, y, is_on)
    writer.writeEvents(events)

    if with_frames:
        width, height = SENSOR_SIZE
        for timestamp_us, channel_values in FRAMES:
            image = np.empty((height, width, 3), dtype=np.uint8)
            image[:, :] = channel_values
            writer.writeFrame(dv.Frame(timestamp_us, image))

    # The writer finishes the file when it is deleted.
    del writer


def test_parse_filename_reads_the_noted_values() -> None:
    """A name gives its period in ms and voltage in mV; the still plate gives 0."""
    assert parse_filename("T_48.8_V_224") == (48.8, 224.0)
    assert parse_filename("T_0_V_0") == (0.0, 0.0)


def test_parse_filename_converts_a_noted_frequency_to_a_period() -> None:
    """A name with a voltage in mV and a frequency in Hz gives the period in ms."""
    assert parse_filename("A_435.5_F_4") == (250.0, 435.5)


def test_parse_filename_refuses_other_names() -> None:
    """A name of neither form is refused, so a misnamed file can't get a label."""
    with pytest.raises(ValueError):
        parse_filename("recording_3")


def test_read_recording_returns_the_written_events_and_mean_frame(
    tmp_path: Path,
) -> None:
    """The events, sensor size, mean frame and noted values come back as written."""
    path = tmp_path / "T_50_V_200.aedat4"
    _write_made_up_recording(path, with_frames=True)
    first_timestamp_us = EVENTS[0][0]
    # Every pixel of both frames averages to 30: (10 + 20 + 30 + 30 + 40 + 50) / 6.
    mean_brightness = 30.0

    recording = read_recording(path)

    assert recording.name == "T_50_V_200"
    assert recording.t.tolist() == [event[0] - first_timestamp_us for event in EVENTS]
    assert recording.x.tolist() == [event[1] for event in EVENTS]
    assert recording.y.tolist() == [event[2] for event in EVENTS]
    assert recording.polarity.tolist() == [int(event[3]) for event in EVENTS]
    assert recording.sensor_size == SENSOR_SIZE
    assert recording.mean_frame.shape == (SENSOR_SIZE[1], SENSOR_SIZE[0])
    assert np.all(recording.mean_frame == mean_brightness)
    assert (recording.noted_period_ms, recording.noted_peak_to_peak_mv) == (50.0, 200.0)


def test_read_recording_refuses_a_file_without_frames(tmp_path: Path) -> None:
    """A file with events but no APS frames is refused, since it has no mean frame."""
    path = tmp_path / "T_50_V_200.aedat4"
    _write_made_up_recording(path, with_frames=False)

    with pytest.raises(ValueError, match="no frame stream"):
        read_recording(path)


def test_list_recordings_returns_only_aedat4_files_sorted_by_name(
    tmp_path: Path,
) -> None:
    """Other files are left out, and the .aedat4 files are sorted by name."""
    for name in ["T_50_V_200.aedat4", "notes.txt", "T_20_V_100.aedat4"]:
        (tmp_path / name).touch()

    paths = list_recordings(tmp_path)

    assert [path.name for path in paths] == ["T_20_V_100.aedat4", "T_50_V_200.aedat4"]

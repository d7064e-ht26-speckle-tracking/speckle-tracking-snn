"""Tests of building the dataset of windows in dataset.py from made-up recordings.

WindowDataset reads its recordings from .aedat4 files. Here pytest's monkeypatch
replaces read_recording in dataset.py, for the length of each test, with a lookup
of two made-up Recordings by name, so the rest of the chain runs as it would on
real recordings: the label, camera shift, sign matching, crop, frames and windows.

Each made-up plate vibrates with a true displacement whose sign is known. Its
event rate follows the plate's speed, and its polarities follow a brightness
pattern: on the left half of the plate, events are ON while the true displacement
falls and OFF while it rises, and on the right half the opposite. Plate 2 is
seen by a camera moved by SHIFT, and its first turning point is at -A, so
make_sine_label gives it the opposite sign of plate 1, the reference.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from scipy.ndimage import gaussian_filter

import speckle_tracking.dataset as dataset_module
from speckle_tracking.dataset import WindowDataset, load_set
from speckle_tracking.encoding import (
    Crop,
    EncodingSettings,
    cut_windows,
    encode_recording,
    place_crop,
)
from speckle_tracking.recordings import Recording
from speckle_tracking.run_config import RunConfig

# The vibration_event_times_us fixture: period in ms, turning point in ms, seed.
VibrationEventTimes = Callable[[float, float, int], npt.NDArray[np.int64]]

REFERENCE_NAME = "plate_1"
OTHER_NAME = "plate_2"
SHIFT = (0, 10)  # rows, columns by which plate 2's camera is moved
FRAME_SMOOTHING_PX = 4  # pixels, so the mean frame has features a few pixels wide
NOTED_PEAK_TO_PEAK_MV = 200.0  # mV, so A = 0.1 mm
SHORTER_US = 3_000_000  # µs, the length plate 2 is cut to for whole recordings


@dataclass(frozen=True)
class _Plate:
    """A made-up plate with true displacement d(t) = sign A cos(2 pi (t - t_turn) / T).

    Attributes
    ----------
    period_ms — the vibration period T in ms.
    turning_point_ms — the first turning point t_turn in ms.
    sign — +1 if the true displacement is +A at t_turn, -1 if it is -A.
    seed — the seed of the plate's random events.
    shift — the rows and columns by which the plate's camera is moved from the
        reference's.
    """

    period_ms: float
    turning_point_ms: float
    sign: int
    seed: int
    shift: tuple[int, int]


PLATES = {
    REFERENCE_NAME: _Plate(
        period_ms=50.0, turning_point_ms=12.0, sign=1, seed=0, shift=(0, 0)
    ),
    OTHER_NAME: _Plate(
        period_ms=40.0, turning_point_ms=8.0, sign=-1, seed=1, shift=SHIFT
    ),
}

# A small crop and large blocks keep the frames small: 4 by 8 blocks per frame.
SETTINGS = EncodingSettings(
    reference_crop=Crop(top=100, left=100, height=32, width=64),
    step_us=1000,
    block_px=8,
    window_steps=50,
)


def _made_up_plate(
    made_up_recording: Callable[..., Recording],
    vibration_event_times_us: VibrationEventTimes,
    sensor_size: tuple[int, int],
    name: str,
) -> Recording:
    """Return a made-up recording of the vibrating plate of that name in PLATES."""
    plate = PLATES[name]
    width, height = sensor_size
    rows, columns = plate.shift
    rng = np.random.default_rng(plate.seed)

    t_us = vibration_event_times_us(plate.period_ms, plate.turning_point_ms, plate.seed)
    n_events = len(t_us)
    # Pixels in the reference's coordinates, far enough from the edges to be moved.
    x_reference = rng.integers(0, width - columns, n_events)
    y_reference = rng.integers(0, height - rows, n_events)

    # d = sign A cos(angle) falls where its derivative, -sign A sin(angle), is negative.
    cycle_angles = 2 * np.pi * (t_us / 1e3 - plate.turning_point_ms) / plate.period_ms
    is_falling = plate.sign * np.sin(cycle_angles) > 0
    is_left = x_reference < width // 2
    polarity = (is_falling == is_left).astype(np.int8)

    frame_rng = np.random.default_rng(0)
    frame = gaussian_filter(frame_rng.normal(size=(height, width)), FRAME_SMOOTHING_PX)

    return made_up_recording(
        t_us=t_us,
        x=(x_reference + columns).astype(np.int16),
        y=(y_reference + rows).astype(np.int16),
        polarity=polarity,
        mean_frame=np.roll(frame, plate.shift, axis=(0, 1)),
        noted_period_ms=plate.period_ms,
        noted_peak_to_peak_mv=NOTED_PEAK_TO_PEAK_MV,
        name=name,
    )


@pytest.fixture
def plates(
    made_up_recording: Callable[..., Recording],
    vibration_event_times_us: VibrationEventTimes,
    sensor_size: tuple[int, int],
) -> dict[str, Recording]:
    """Return the made-up recordings of the plates in PLATES, by name."""
    return {
        name: _made_up_plate(
            made_up_recording, vibration_event_times_us, sensor_size, name
        )
        for name in PLATES
    }


@pytest.fixture
def made_up_reading(
    plates: dict[str, Recording], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make dataset.py read the made-up recordings in place of .aedat4 files."""

    def read_made_up_recording(path: Path) -> Recording:
        """Return the made-up recording named by the path's file name."""
        return plates[path.stem]

    monkeypatch.setattr(dataset_module, "read_recording", read_made_up_recording)


@pytest.fixture
def dataset(plates: dict[str, Recording], made_up_reading: None) -> WindowDataset:
    """Return the WindowDataset of both plates, read from the made-up recordings."""
    return WindowDataset(Path("made_up"), list(plates), REFERENCE_NAME, SETTINGS)


@pytest.fixture
def split_file(tmp_path: Path) -> Path:
    """Return a split file with plate 1 in training, plate 2 in validation, no test."""
    path = tmp_path / "split.toml"
    path.write_text(f'training = ["{REFERENCE_NAME}"]\nvalidation = ["{OTHER_NAME}"]\n')
    return path


def _run_config(split_file: Path) -> RunConfig:
    """Return the settings of a made-up run on the made-up plates."""
    return RunConfig(
        name="made_up_run",
        data_folder=Path("made_up"),
        split_file=split_file,
        reference=REFERENCE_NAME,
        encoding=SETTINGS,
        model={},
        warmup_steps=0,
        epochs=1,
        batch_size=1,
        learning_rate=1e-3,
        seed=0,
    )


def test_dataset_holds_each_recordings_windows_in_order(
    plates: dict[str, Recording], dataset: WindowDataset
) -> None:
    """Each recording's windows come in order, encoded at the recording's shift."""
    window_recordings = np.array(dataset.window_recordings)

    for name, recording in plates.items():
        crop = place_crop(SETTINGS.reference_crop, PLATES[name].shift, recording)
        frames, _ = encode_recording(
            recording, crop, SETTINGS.step_us, SETTINGS.block_px
        )
        expected_windows = cut_windows(frames, SETTINGS.window_steps)
        in_recording = window_recordings == name

        assert np.array_equal(dataset.frames[in_recording].numpy(), expected_windows)

    reference_windows = int((window_recordings == REFERENCE_NAME).sum())
    assert set(window_recordings[:reference_windows]) == {REFERENCE_NAME}
    assert set(window_recordings[reference_windows:]) == {OTHER_NAME}


def test_dataset_displacement_is_the_label_at_each_step_end(
    dataset: WindowDataset,
) -> None:
    """Each window's displacement is its recording's label at each step's end."""
    window_recordings = np.array(dataset.window_recordings)

    for name, label in dataset.labels.items():
        in_recording = window_recordings == name
        step_end_us = dataset.step_end_us[in_recording]
        n_windows = int(in_recording.sum())
        n_steps = n_windows * SETTINGS.window_steps
        expected_step_end_us = SETTINGS.step_us * np.arange(1, n_steps + 1)
        expected_displacement = label.displacement(step_end_us)

        assert np.array_equal(step_end_us.ravel(), expected_step_end_us)
        assert np.allclose(
            dataset.displacement[in_recording].numpy(), expected_displacement
        )


def test_dataset_flips_the_label_whose_sign_opposes_the_reference(
    dataset: WindowDataset,
) -> None:
    """Both matched labels are +A where their plate's true displacement is +A."""
    for name, plate in PLATES.items():
        label = dataset.labels[name]
        # The true displacement is +A at t_turn for sign +1, half a period later for -1.
        half_periods_to_plus_A = 0 if plate.sign == 1 else 1
        half_period_ms = plate.period_ms / 2
        plus_A_ms = plate.turning_point_ms + half_periods_to_plus_A * half_period_ms
        plus_A_us = np.array([round(plus_A_ms * 1e3)])  # µs

        assert np.allclose(label.displacement(plus_A_us), label.A, rtol=1e-2)


def test_dataset_items_are_one_windows_frames_and_displacement(
    dataset: WindowDataset,
) -> None:
    """Item i is window i's frames and displacement; a frame is 2 by 4 by 8."""
    frames, displacement = dataset[3]

    assert np.array_equal(frames.numpy(), dataset.frames[3].numpy())
    assert np.array_equal(displacement.numpy(), dataset.displacement[3].numpy())
    assert dataset.frame_shape == (2, 4, 8)
    assert len(dataset) == len(dataset.window_recordings)


def test_whole_recordings_are_padded_to_the_longest_with_a_mask(
    plates: dict[str, Recording], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plate 2, cut to 3 s, is padded to plate 1's length; its item is 3 s long."""
    other = plates[OTHER_NAME]
    is_kept = other.t < SHORTER_US
    plates[OTHER_NAME] = replace(
        other,
        t=other.t[is_kept],
        x=other.x[is_kept],
        y=other.y[is_kept],
        polarity=other.polarity[is_kept],
    )
    monkeypatch.setattr(
        dataset_module, "read_recording", lambda path: plates[path.stem]
    )
    whole_settings = replace(SETTINGS, window_steps=None)

    whole = WindowDataset(Path("made_up"), list(plates), REFERENCE_NAME, whole_settings)

    steps = {name: int(plates[name].t[-1] // SETTINGS.step_us) for name in plates}
    assert whole.window_recordings == [REFERENCE_NAME, OTHER_NAME]
    assert whole.frames.shape[1] == steps[REFERENCE_NAME]
    assert whole.is_real_step.sum(dim=1).tolist() == [
        steps[REFERENCE_NAME],
        steps[OTHER_NAME],
    ]
    # The padding after plate 2's end holds no events.
    assert whole.frames[1, steps[OTHER_NAME] :].sum() == 0
    frames, displacement = whole[1]
    assert len(frames) == len(displacement) == steps[OTHER_NAME]


def test_load_set_builds_the_named_set(split_file: Path, made_up_reading: None) -> None:
    """The validation set holds the windows of plate 2 only."""
    validation = load_set(_run_config(split_file), split_file, "validation")

    assert set(validation.window_recordings) == {OTHER_NAME}
    assert list(validation.labels) == [OTHER_NAME]


def test_load_set_refuses_an_empty_set(split_file: Path) -> None:
    """The split file lists no test set, so load_set raises ValueError."""
    with pytest.raises(ValueError, match="no test set"):
        load_set(_run_config(split_file), split_file, "test")

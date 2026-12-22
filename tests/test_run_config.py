"""Tests of reading a run file in run_config.py, from made-up run files."""

from pathlib import Path

import pytest

from speckle_tracking.run_config import read_run_config

# A run file with every setting; WINDOW_STEPS and BATCH_SIZE are filled in per test.
RUN_FILE = """
data_folder = "data/made_up"
split_file = "configs/split_made_up.toml"
reference = "A_100_F_50"

[encoding]
crop = {{ top = 0, left = 0, height = 32, width = 64 }}
step_us = 1000
block_px = 4
window_steps = {window_steps}

[model]
name = "ConvSNN"

[training]
warmup_steps = 50
epochs = 2
batch_size = {batch_size}
learning_rate = 1e-3
seed = 0
"""


def _run_file(tmp_path: Path, window_steps: str, batch_size: int) -> Path:
    """Write a made-up run file with the given window length and batch size."""
    path = tmp_path / "run_made_up.toml"
    path.write_text(RUN_FILE.format(window_steps=window_steps, batch_size=batch_size))
    return path


def test_a_number_of_steps_is_the_window_length(tmp_path: Path) -> None:
    """window_steps = 200 gives windows of 200 steps."""
    config = read_run_config(_run_file(tmp_path, "200", batch_size=8))

    assert config.encoding.window_steps == 200


def test_whole_gives_one_window_per_recording(tmp_path: Path) -> None:
    """window_steps = "whole" gives None, one window per whole recording."""
    config = read_run_config(_run_file(tmp_path, '"whole"', batch_size=1))

    assert config.encoding.window_steps is None


def test_whole_recordings_need_a_batch_size_of_1(tmp_path: Path) -> None:
    """Whole recordings differ in length, so a batch of 8 is refused."""
    with pytest.raises(ValueError, match="batch_size must be 1"):
        read_run_config(_run_file(tmp_path, '"whole"', batch_size=8))


def test_another_word_is_refused(tmp_path: Path) -> None:
    """A misspelled "whole" isn't taken as a window length."""
    with pytest.raises(ValueError, match="window_steps"):
        read_run_config(_run_file(tmp_path, '"hole"', batch_size=1))


def test_no_gradient_limit_by_default(tmp_path: Path) -> None:
    """A run file without max_gradient_norm sets no limit, 0."""
    config = read_run_config(_run_file(tmp_path, "200", batch_size=8))

    assert config.max_gradient_norm == 0.0


def test_the_gradient_limit_is_read(tmp_path: Path) -> None:
    """max_gradient_norm = 2.5 in [training] gives a limit of 2.5."""
    path = _run_file(tmp_path, "200", batch_size=8)
    path.write_text(path.read_text() + "max_gradient_norm = 2.5\n")

    config = read_run_config(path)

    assert config.max_gradient_norm == 2.5


def test_a_constant_learning_rate_by_default(tmp_path: Path) -> None:
    """A run file without learning_rate_schedule keeps the learning rate constant."""
    config = read_run_config(_run_file(tmp_path, "200", batch_size=8))

    assert config.learning_rate_schedule == "constant"


def test_the_cosine_schedule_is_read(tmp_path: Path) -> None:
    """learning_rate_schedule = "cosine" in [training] gives the cosine schedule."""
    path = _run_file(tmp_path, "200", batch_size=8)
    path.write_text(path.read_text() + 'learning_rate_schedule = "cosine"\n')

    config = read_run_config(path)

    assert config.learning_rate_schedule == "cosine"


def test_an_unknown_schedule_is_refused(tmp_path: Path) -> None:
    """A misspelled schedule isn't taken as a constant learning rate."""
    path = _run_file(tmp_path, "200", batch_size=8)
    path.write_text(path.read_text() + 'learning_rate_schedule = "cosin"\n')

    with pytest.raises(ValueError, match="learning_rate_schedule"):
        read_run_config(path)

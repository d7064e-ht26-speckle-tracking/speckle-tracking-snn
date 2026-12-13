"""Tests of reading split files in splits.py, on small files written for each test."""

from pathlib import Path

import pytest

from speckle_tracking.splits import Split, read_split


def _write_split_file(folder: Path, text: str) -> Path:
    """Write a split file with the given TOML text into a folder and return its path."""
    path = folder / "split.toml"
    path.write_text(text)
    return path


def test_read_split_returns_the_names_in_each_set(tmp_path: Path) -> None:
    """Each set's recording names come back in the order the file lists them."""
    path = _write_split_file(
        tmp_path,
        'training = ["T_15.48_V_249", "T_33.8_V_542"]\n'
        'validation = ["T_48.8_V_224"]\n'
        'test = ["T_93.6_V_320"]\n',
    )

    split = read_split(path)

    assert split == Split(
        training=("T_15.48_V_249", "T_33.8_V_542"),
        validation=("T_48.8_V_224",),
        test=("T_93.6_V_320",),
    )


def test_read_split_gives_an_empty_test_set_when_none_is_listed(
    tmp_path: Path,
) -> None:
    """The test set may be left out of a split file."""
    path = _write_split_file(
        tmp_path, 'training = ["T_15.48_V_249"]\nvalidation = ["T_48.8_V_224"]\n'
    )

    split = read_split(path)

    assert split.test == ()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            'training = ["T_15.48_V_249", "T_48.8_V_224"]\n'
            'validation = ["T_48.8_V_224"]\n',
            "more than once",
        ),
        (
            'training = ["T_15.48_V_249"]\n'
            'validation = ["T_48.8_V_224"]\n'
            'testing = ["T_93.6_V_320"]\n',
            "unknown sets",
        ),
        ('training = ["T_15.48_V_249"]\n', "lacks the sets"),
    ],
    ids=["recording in two sets", "unknown set", "no validation set"],
)
def test_read_split_refuses_a_wrong_split_file(
    tmp_path: Path, text: str, message: str
) -> None:
    """A recording in two sets, an unknown set or a missing set is refused."""
    path = _write_split_file(tmp_path, text)

    with pytest.raises(ValueError, match=message):
        read_split(path)

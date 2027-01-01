# ABOUTME: Unit tests for output file handling: overwrite rules and the temporary partial file.
# ABOUTME: These tests need no GPU.
from pathlib import Path

import pytest

from vsr_converter.errors import ConversionError
from vsr_converter.output import partial_output


def test_success_moves_the_partial_file_into_place(tmp_path: Path) -> None:
    source, target = tmp_path / "in.mkv", tmp_path / "out.mkv"
    source.write_text("in")
    with partial_output(source, target, overwrite=False) as partial:
        assert partial.suffix == ".mkv"
        partial.write_text("done")
        assert not target.exists()
    assert target.read_text() == "done"
    assert sorted(tmp_path.iterdir()) == [source, target]


def test_failure_removes_the_partial_file_and_keeps_the_old_output(tmp_path: Path) -> None:
    source, target = tmp_path / "in.mkv", tmp_path / "out.mkv"
    source.write_text("in")
    target.write_text("old")
    with pytest.raises(KeyboardInterrupt), partial_output(source, target, overwrite=True) as partial:
        partial.write_text("half")
        raise KeyboardInterrupt
    assert target.read_text() == "old"
    assert sorted(tmp_path.iterdir()) == [source, target]


def test_existing_output_needs_overwrite(tmp_path: Path) -> None:
    source, target = tmp_path / "in.mkv", tmp_path / "out.mkv"
    source.write_text("in")
    target.write_text("old")
    with pytest.raises(ConversionError, match="--overwrite"), partial_output(source, target, overwrite=False):
        pass


def test_input_cannot_be_the_output(tmp_path: Path) -> None:
    source = tmp_path / "in.mkv"
    source.write_text("in")
    with pytest.raises(ConversionError, match="same file"), partial_output(source, source, overwrite=True):
        pass


def test_missing_input_and_missing_output_folder(tmp_path: Path) -> None:
    source = tmp_path / "in.mkv"
    with pytest.raises(ConversionError, match="not found"), partial_output(source, tmp_path / "o.mkv", overwrite=False):
        pass
    source.write_text("in")
    with pytest.raises(ConversionError, match="folder"), partial_output(source, tmp_path / "x/o.mkv", overwrite=False):
        pass

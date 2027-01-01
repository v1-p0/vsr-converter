# ABOUTME: Writes the output through a temporary partial file and moves it into place on success.
# ABOUTME: An interrupted or failed conversion never leaves a broken or half-written output.
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from vsr_converter.errors import ConversionError


def check_paths(source: Path, target: Path, *, overwrite: bool) -> None:
    if not source.is_file():
        raise ConversionError(f"input file not found: {source}")
    if not target.parent.is_dir():
        raise ConversionError(f"output folder does not exist: {target.parent}")
    if target.exists():
        if target.samefile(source):
            raise ConversionError("input and output are the same file")
        if not overwrite:
            raise ConversionError(f"output already exists: {target} (use --overwrite to replace it)")


@contextmanager
def partial_output(source: Path, target: Path, *, overwrite: bool) -> Generator[Path]:
    check_paths(source, target, overwrite=overwrite)
    # The suffix stays last because FFmpeg picks the container from it.
    partial = target.with_name(f".{target.stem}.partial{target.suffix}")
    try:
        yield partial
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)

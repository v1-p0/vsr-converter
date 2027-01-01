# ABOUTME: Batch processing: finds the videos in a folder and converts them one after the other.
# ABOUTME: Skips files that have an output, and continues after a file that fails.
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from vsr_converter.errors import ConversionError

VIDEO_SUFFIXES = {
    *(".3gp", ".avi", ".flv", ".m2ts", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".mts", ".mxf"),
    *(".ogv", ".ts", ".vob", ".webm", ".wmv"),
}


@dataclass(frozen=True)
class Job:
    source: Path
    target: Path


class Status(Enum):
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class Outcome:
    job: Job
    status: Status
    detail: str


def _natural_order(path: Path) -> list[tuple[int, str]]:
    """Sort "e2" before "e10"."""
    parts = re.findall(r"\d+|\D+", str(path).lower())
    return [(int(part), "") if part.isdecimal() else (-1, part) for part in parts]


def plan_jobs(source: Path, target: Path, *, recursive: bool = False, container: str = "mkv") -> list[Job]:
    if not source.is_dir():
        raise ConversionError(f"input is not a folder: {source}")
    if source.resolve() == target.resolve():
        raise ConversionError("input and output must be different folders")
    jobs: dict[Path, Job] = {}
    for path in sorted(source.rglob("*") if recursive else source.iterdir(), key=_natural_order):
        relative = path.relative_to(source)
        hidden = any(part.startswith(".") for part in relative.parts)
        # The output folder can be inside the input folder. Its files are results, not sources.
        is_result = path.resolve().is_relative_to(target.resolve())
        if hidden or is_result or path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            continue
        output = target / relative.with_suffix(f".{container}")
        if output in jobs:
            raise ConversionError(f"{jobs[output].source} and {path} have the same output name: rename one of them")
        jobs[output] = Job(path, output)
    if not jobs:
        raise ConversionError(f"no video files in {source}")
    return list(jobs.values())


def run_jobs(jobs: list[Job], convert: Callable[[Job], str], *, overwrite: bool) -> Iterator[Outcome]:
    """Convert each file and yield its outcome. `convert` returns a short description of the result."""
    for job in jobs:
        # Outputs appear only when they are complete, so an existing output is a finished file.
        if job.target.exists() and not overwrite:
            yield Outcome(job, Status.SKIPPED, "output exists")
            continue
        try:
            job.target.parent.mkdir(parents=True, exist_ok=True)
            yield Outcome(job, Status.DONE, convert(job))
        except ConversionError as error:
            yield Outcome(job, Status.FAILED, str(error))
        except Exception as error:  # An unexpected failure must not stop a long unattended batch.
            yield Outcome(job, Status.FAILED, f"{type(error).__name__}: {error}")

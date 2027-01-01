# ABOUTME: Unit tests for batch processing: which files are found, skipped, converted and reported.
# ABOUTME: A plain function stands in for the converter, so these tests need no GPU.
from pathlib import Path

import pytest

from vsr_converter.batch import Job, Outcome, Status, plan_jobs, run_jobs
from vsr_converter.errors import ConversionError


def make_files(folder: Path, *names: str) -> None:
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def names(jobs: list[Job], source: Path, target: Path) -> list[tuple[str, str]]:
    return [(str(j.source.relative_to(source)), str(j.target.relative_to(target))) for j in jobs]


def test_finds_videos_in_natural_order_and_ignores_other_files(tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "out"
    make_files(source, "e10.mkv", "e2.MP4", "notes.txt", ".e3.partial.mkv", "sub/e1.mkv")
    assert names(plan_jobs(source, target), source, target) == [("e2.MP4", "e2.mkv"), ("e10.mkv", "e10.mkv")]


def test_recursive_keeps_the_folders(tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "in/converted"
    make_files(source, "a.mkv", "s1/b.avi", "converted/a.mkv", ".hidden/c.mkv")
    jobs = plan_jobs(source, target, recursive=True, container="mp4")
    assert names(jobs, source, target) == [("a.mkv", "a.mp4"), ("s1/b.avi", "s1/b.mp4")]


def test_sources_with_the_same_output_name_are_an_error(tmp_path: Path) -> None:
    make_files(tmp_path / "in", "a.mkv", "a.mp4")
    with pytest.raises(ConversionError, match=r"a\.mkv.*a\.mp4"):
        plan_jobs(tmp_path / "in", tmp_path / "out")


def test_folder_mistakes_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ConversionError, match="not a folder"):
        plan_jobs(tmp_path / "missing", tmp_path / "out")
    (tmp_path / "in").mkdir()
    with pytest.raises(ConversionError, match="no video files"):
        plan_jobs(tmp_path / "in", tmp_path / "out")
    make_files(tmp_path / "in", "a.mkv")
    with pytest.raises(ConversionError, match="different"):
        plan_jobs(tmp_path / "in", tmp_path / "in")


def test_failures_do_not_stop_the_batch(tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "out"
    make_files(source, "a.mkv", "b.mkv", "c.mkv", "d.mkv")
    make_files(target, "a.mkv")
    converted: list[str] = []

    def convert(job: Job) -> str:
        converted.append(job.source.name)
        if job.source.name == "b.mkv":
            raise ConversionError("bad file")
        if job.source.name == "c.mkv":
            raise RuntimeError("driver crash")
        return "fine"

    outcomes = list(run_jobs(plan_jobs(source, target), convert, overwrite=False))
    assert converted == ["b.mkv", "c.mkv", "d.mkv"]
    assert [(o.status, o.detail) for o in outcomes] == [
        (Status.SKIPPED, "output exists"),
        (Status.FAILED, "bad file"),
        (Status.FAILED, "RuntimeError: driver crash"),
        (Status.DONE, "fine"),
    ]


def test_overwrite_converts_finished_files_again(tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "out"
    make_files(source, "s/a.mkv")
    make_files(target, "s/a.mkv")
    jobs = plan_jobs(source, target, recursive=True)
    (outcome,) = run_jobs(jobs, lambda job: "again", overwrite=True)
    assert outcome == Outcome(jobs[0], Status.DONE, "again")


def test_output_folders_are_created(tmp_path: Path) -> None:
    make_files(tmp_path / "in", "s/a.mkv")
    jobs = plan_jobs(tmp_path / "in", tmp_path / "out", recursive=True)
    list(run_jobs(jobs, lambda job: str(job.target.write_text("x")), overwrite=False))
    assert (tmp_path / "out/s/a.mkv").exists()

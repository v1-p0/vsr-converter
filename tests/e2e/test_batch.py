# ABOUTME: End-to-end tests for the batch command: real folders, real files and the real GPU.
# ABOUTME: They check resume, failures, the report, profiles from the user's file and interruption.
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.conftest import COMMAND, MakeClip, Probe, run_command

pytestmark = pytest.mark.gpu


@pytest.fixture
def folders(make_clip: MakeClip, tmp_path: Path) -> tuple[Path, Path]:
    source, clip = tmp_path / "in", make_clip("clip.mkv", source="testsrc2=s=320x180:r=24:d=0.25")
    (source / "season").mkdir(parents=True)
    shutil.copy(clip, source / "a.mkv")
    shutil.copy(clip, source / "season/b.mkv")
    return source, tmp_path / "out"


def test_converts_the_folder_then_skips_finished_files(folders: tuple[Path, Path], probe: Probe) -> None:
    source, target = folders
    first = run_command("batch", source, target, "--recursive")
    assert (first.returncode, first.stderr) == (0, "")
    assert first.stdout.splitlines()[-1] == "2 done, 0 skipped, 0 failed"
    assert probe(target / "season/b.mkv")["streams"][0]["width"] == 640
    times = [path.stat().st_mtime_ns for path in sorted(target.rglob("*.mkv"))]

    second = run_command("batch", source, target, "--recursive")
    assert (second.returncode, second.stderr) == (0, "")
    assert second.stdout.splitlines()[-1] == "0 done, 2 skipped, 0 failed"
    assert [path.stat().st_mtime_ns for path in sorted(target.rglob("*.mkv"))] == times


def test_a_broken_file_is_reported_and_the_rest_is_converted(folders: tuple[Path, Path]) -> None:
    source, target = folders
    (source / "0-broken.mkv").write_text("not a video")
    result = run_command("batch", source, target)
    assert result.returncode == 1
    lines = result.stdout.splitlines()
    assert lines[0].startswith("[1/2] failed 0-broken.mkv: ")
    assert lines[1].startswith("[2/2] done a.mkv: 640x360")
    assert lines[-1] == "1 done, 0 skipped, 1 failed"
    assert [path.name for path in target.iterdir()] == ["a.mkv"]


def test_profile_from_the_user_file(folders: tuple[Path, Path], tmp_path: Path, probe: Probe) -> None:
    source, target = folders
    config = tmp_path / "config/vsr-converter/profiles.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[big]\nquality = "low"\nscale = 4\n')
    options = ("--profile", "big", "--container", "mp4")
    result = run_command("batch", source, target, *options, XDG_CONFIG_HOME=str(tmp_path / "config"))
    assert (result.returncode, result.stderr) == (0, "")
    assert probe(target / "a.mp4")["streams"][0]["width"] == 1280


def test_interrupt_stops_the_batch_and_leaves_no_partial_file(make_clip: MakeClip, tmp_path: Path) -> None:
    source, target = tmp_path / "in", tmp_path / "out"
    source.mkdir()
    shutil.move(make_clip("clip.mkv", source="testsrc2=s=1280x720:r=30:d=10"), source / "a.mkv")
    shutil.copy(source / "a.mkv", source / "b.mkv")
    env = {**os.environ, "XDG_CONFIG_HOME": "/nonexistent"}
    command = [str(COMMAND), "batch", str(source), str(target), "--quality", "ultra"]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        # A shell that runs the tests in the background makes its children ignore Ctrl-C.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    deadline = time.monotonic() + 30
    while not list(target.glob(".*partial*")) and time.monotonic() < deadline:
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    stdout, stderr = process.communicate(timeout=30)
    assert process.returncode == 130
    assert "interrupted" in stderr
    assert stdout.splitlines()[-1] == "0 done, 0 skipped, 0 failed, 2 not finished"
    assert list(target.iterdir()) == []


def test_batch_needs_a_gpu_before_it_starts(folders: tuple[Path, Path]) -> None:
    result = run_command("batch", *folders, CUDA_VISIBLE_DEVICES="")
    assert result.returncode == 1
    assert "no usable NVIDIA GPU" in result.stderr
    assert result.stdout == ""

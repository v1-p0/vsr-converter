# ABOUTME: End-to-end tests for frame generation with the real command and the real GPU.
# ABOUTME: They check frame times, duration, motion, scene cuts and combinations with other effects.
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import MakeClip, Probe, frame_times, run_command, run_ffmpeg

pytestmark = pytest.mark.gpu

NO_SCALE = ("--quality", "none", "--scale", "1")


def luma_frames(path: Path, width: int, height: int) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough"]
    raw = subprocess.run([*command, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width)


def test_doubling_makes_moving_objects_smoother(tmp_path: Path) -> None:
    source, target = tmp_path / "box.mkv", tmp_path / "out.mkv"
    box = "color=gray:s=320x192:r=24:d=0.5[b];color=white:s=48x48:r=24:d=0.5[w];[b][w]overlay=x=16+8*n:y=72"
    run_ffmpeg("-filter_complex", box, "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", source)
    result = run_command("convert", source, target, *NO_SCALE, "--fps", "2x")
    assert (result.returncode, result.stderr) == (0, "")
    assert "12 frames" in result.stdout and "24 written" in result.stdout
    bright = luma_frames(target, 320, 192) > 190
    centres = [float(np.nonzero(frame)[1].mean()) for frame in bright]
    # The box moves 8 pixels in a source frame, so 4 in an output frame. The last frame is shown twice.
    assert np.diff(centres[:-1]) == pytest.approx([4] * 22, abs=1.0)
    assert frame_times(target) == pytest.approx([n / 48 for n in range(24)], abs=0.0015)


def test_target_rate_gives_constant_frame_times(rich_clip: Path, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mkv"
    result = run_command("convert", rich_clip, target, "--fps", "60")
    assert (result.returncode, result.stderr) == (0, "")
    streams = probe(target)["streams"]
    assert (streams[0]["width"], streams[0]["avg_frame_rate"]) == (640, "60/1")
    assert [s["codec_type"] for s in streams] == ["video", "audio", "audio", "subtitle", "attachment"]
    assert frame_times(target) == pytest.approx([n / 60 for n in range(60)], abs=0.0011)


def test_scene_cut_is_not_blended(tmp_path: Path) -> None:
    source, target = tmp_path / "cut.mkv", tmp_path / "out.mkv"
    scenes = "testsrc2=s=320x192:r=24:d=0.25[a];mandelbrot=s=320x192:r=24,trim=duration=0.25,format=yuv420p[b]"
    graph = f"{scenes};[a]format=yuv420p,setsar=1[a1];[b]setsar=1[b1];[a1][b1]concat"
    run_ffmpeg("-filter_complex", graph, "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", source)
    assert run_command("convert", source, target, *NO_SCALE, "--fps", "4x").returncode == 0
    before, after = luma_frames(source, 320, 192)[5:7].astype(int)
    for frame in luma_frames(target, 320, 192)[20:25].astype(int):
        assert min(np.abs(frame - before).mean(), np.abs(frame - after).mean()) < 4


def test_variable_frame_rate_is_doubled_in_place(make_clip: MakeClip, tmp_path: Path) -> None:
    options = ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "select='not(eq(mod(n,5),2))'", "-fps_mode", "vfr")
    source, target = make_clip("vfr.mkv", *options), tmp_path / "out.mkv"
    assert run_command("convert", source, target, *NO_SCALE, "--fps", "2x").returncode == 0
    times = frame_times(source)
    assert frame_times(target)[::2] == pytest.approx(times, abs=0.0011)
    middles = [(a + b) / 2 for a, b in itertools.pairwise(times)]
    assert frame_times(target)[1:-1:2] == pytest.approx(middles, abs=0.0011)


def test_all_effects_together(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mp4"
    options = ("--profile", "quality", "--hdr", "--fps", "59.94")
    result = run_command("convert", make_clip("clip.mkv"), target, *options)
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    assert (stream["width"], stream["color_transfer"], stream["avg_frame_rate"]) == (640, "smpte2084", "60000/1001")


def test_source_that_is_fast_enough_keeps_its_rate(make_clip: MakeClip, tmp_path: Path) -> None:
    source, target = make_clip("clip.mkv"), tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--fps", "24")
    assert result.returncode == 0
    assert result.stderr == "warning: clip.mkv: the source already has 24 fps, so no frames are generated\n"
    assert frame_times(target) == pytest.approx(frame_times(source), abs=0.0011)

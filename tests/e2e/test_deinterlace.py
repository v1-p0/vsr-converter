# ABOUTME: End-to-end tests for interlaced video with the real command and the real GPU.
# ABOUTME: They check the frame rate, the times, the sound and that no comb lines stay in the picture.
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import MakeClip, Probe, frame_times, interlaced_options, run_command, run_ffmpeg

pytestmark = pytest.mark.gpu

MOVING = "testsrc2=s=320x240:r=50:d=1"


def combing(path: Path) -> float:
    """How much neighbour lines differ more than lines with a distance of two, in the picture at 0.5 s."""
    command = ["ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(path), "-frames:v", "1"]
    data = subprocess.run([*command, "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True)
    picture = np.frombuffer(data.stdout, np.uint8).reshape(240, 320).astype(float)
    neighbour = np.abs(picture[1:-1] - picture[:-2]) + np.abs(picture[1:-1] - picture[2:])
    return float(np.maximum(neighbour - 2 * np.abs(picture[:-2] - picture[2:]), 0).mean())


@pytest.mark.parametrize(
    "encoder", [(), ("-c:v", "mpeg2video", "-q:v", "2"), ("-c:v", "prores_ks", "-pix_fmt", "yuv422p10le")]
)
def test_one_frame_for_each_field(encoder: tuple[str, ...], make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    source = make_clip("i.mov" if "prores_ks" in encoder else "i.mkv", *interlaced_options(*encoder), source=MOVING)
    target = tmp_path / "out.mkv"
    result = run_command("convert", source, target)
    assert (result.returncode, result.stderr) == (0, "")
    assert "25 frames, 50 written" in result.stdout
    stream = probe(target)["streams"][0]
    assert (stream["r_frame_rate"], stream["nb_read_frames"]) == ("50/1", "50")
    start = frame_times(source)[0]
    assert frame_times(target) == pytest.approx([start + n / 50 for n in range(50)], abs=0.0011)


def test_comb_lines_are_removed(make_clip: MakeClip, tmp_path: Path) -> None:
    source = make_clip("i.mkv", *interlaced_options(), source=MOVING)
    options = ("--quality", "none", "--scale", "1", "--fps", "100", "--cq", "10")
    for mode in ("double", "single", "off"):
        assert run_command("convert", source, tmp_path / f"{mode}.mkv", *options, "--deinterlace", mode).returncode == 0
    # The picture itself also has some detail with a height of one line.
    detail = combing(make_clip("p.mkv", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", source=MOVING))
    combs = {mode: combing(tmp_path / f"{mode}.mkv") - detail for mode in ("double", "single", "off")}
    assert combs["off"] > 0.3
    assert max(combs["double"], combs["single"]) < combs["off"] / 4


@pytest.mark.parametrize(("mode", "frames"), [("single", 25), ("off", 25)])
def test_other_modes_keep_the_frame_rate(
    mode: str, frames: int, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("i.mkv", *interlaced_options(), source=MOVING), tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--deinterlace", mode)
    assert result.returncode == 0
    assert ("interlaced" in result.stderr) == (mode == "off")
    assert probe(target)["streams"][0]["nb_read_frames"] == str(frames)
    assert frame_times(target) == pytest.approx(frame_times(source), abs=0.0011)


@pytest.mark.parametrize(("fps", "count"), [("2x", 100), ("60", 60)])
def test_frame_generation_starts_from_the_double_rate(
    fps: str, count: int, make_clip: MakeClip, tmp_path: Path
) -> None:
    source, target = make_clip("i.mkv", *interlaced_options(), source=MOVING), tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--fps", fps)
    assert (result.returncode, result.stderr) == (0, "")
    times = frame_times(target)
    assert len(times) == count
    assert times == pytest.approx([n / count for n in range(count)], abs=0.0011)


def test_sound_stays_in_sync(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    video, source, target = (
        make_clip("i.mkv", *interlaced_options(), source=MOVING),
        tmp_path / "av.mkv",
        tmp_path / "o.mkv",
    )
    run_ffmpeg("-i", video, "-f", "lavfi", "-i", "sine=440:d=1", "-c:v", "copy", "-c:a", "flac", source)
    result = run_command("convert", source, target)
    assert (result.returncode, result.stderr) == (0, "")
    before, after = ([float(stream["start_time"]) for stream in probe(path)["streams"]] for path in (source, target))
    assert after == pytest.approx(before, abs=0.0011)

# ABOUTME: End-to-end tests: run the installed vsr-converter command on real files with the real GPU.
# ABOUTME: They check picture size, colour, timing, copied streams and error messages.
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import MakeClip, Probe, frame_times, mean_yuv, run_command, run_ffmpeg

H264 = ("-c:v", "libx264", "-pix_fmt", "yuv420p")
# One flat colour. Its mean value shows a wrong matrix or range immediately.
FLAT = "color=0xC04080:s=320x180:r=24:d=0.5"


def convert(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return run_command("convert", *args)


def video(info: dict[str, Any]) -> dict[str, Any]:
    return next(stream for stream in info["streams"] if stream["codec_type"] == "video")


@pytest.mark.gpu
def test_upscales_and_keeps_every_other_stream(rich_clip: Path, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mkv"
    result = convert(rich_clip, target)
    assert (result.returncode, result.stderr) == (0, "")
    assert "24 frames" in result.stdout
    info = probe(target)
    stream = video(info)
    assert (stream["codec_name"], stream["width"], stream["height"]) == ("hevc", 640, 360)
    assert stream["nb_read_frames"] == "24"
    kinds = [s["codec_type"] for s in info["streams"]]
    assert kinds == ["video", "audio", "audio", "subtitle", "attachment"]
    assert [chapter["tags"]["title"] for chapter in info["chapters"]] == ["One", "Two"]
    assert frame_times(target) == pytest.approx(frame_times(rich_clip), abs=0.0011)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("name", "options", "pix_fmt"),
    [
        ("bt709", (*H264, "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709"), "yuv420p"),
        ("untagged-sd", H264, "yuv420p"),
        ("full-range", (*H264, "-vf", "scale=out_range=pc", "-color_range", "pc"), "yuvj420p"),
        (
            "hevc-10-bit",
            ("-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le"),
            "yuv420p10le",
        ),
        ("h264-10-bit-software", ("-c:v", "libx264", "-pix_fmt", "yuv420p10le"), "yuv420p10le"),
        ("h264-422-software", ("-c:v", "libx264", "-pix_fmt", "yuv422p"), "yuv420p"),
        ("mpeg4", ("-c:v", "mpeg4", "-q:v", "2"), "yuv420p"),
        (
            "prores-422-10-bit",
            (
                "-c:v",
                "prores_ks",
            ),
            "yuv420p10le",
        ),
    ],
)
def test_colour_and_bit_depth_are_kept(
    name: str, options: tuple[str, ...], pix_fmt: str, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip(f"{name}.mkv", *options, source=FLAT), tmp_path / "out.mkv"
    result = convert(source, target)
    assert (result.returncode, result.stderr) == (0, "")
    assert video(probe(target))["pix_fmt"] == pix_fmt
    tolerance = 6 if "10" in pix_fmt else 1.5
    assert mean_yuv(target) == pytest.approx(mean_yuv(source), abs=tolerance)


@pytest.mark.gpu
def test_colour_tags_are_written(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mkv"
    assert convert(make_clip("sd.mkv"), target).returncode == 0
    stream = video(probe(target))
    assert (stream["color_space"], stream["color_range"]) == ("smpte170m", "tv")


@pytest.mark.gpu
def test_variable_frame_rate_times_are_kept(make_clip: MakeClip, tmp_path: Path) -> None:
    source = make_clip("vfr.mkv", *H264, "-vf", "select='not(eq(mod(n,5),2))'", "-fps_mode", "vfr")
    target = tmp_path / "out.mkv"
    assert convert(source, target).returncode == 0
    assert frame_times(target) == pytest.approx(frame_times(source), abs=0.0011)


@pytest.mark.gpu
def test_picture_stays_close_to_the_source(make_clip: MakeClip, tmp_path: Path) -> None:
    source, target = make_clip("clip.mkv", *H264, "-crf", "10"), tmp_path / "out.mkv"
    assert convert(source, target).returncode == 0
    graph = "[0:v]scale=320:180:flags=area[a];[a][1:v]psnr"
    command = ["ffmpeg", "-v", "info", "-i", str(target), "-i", str(source), "-lavfi", graph, "-f", "null", "-"]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stderr
    assert float(output.split("average:")[1].split()[0]) > 28


@pytest.mark.gpu
def test_anamorphic_and_rotated_video_keep_their_shape(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    flat = make_clip("sar.mp4", *H264, "-vf", "setsar=4/3")
    rotated = tmp_path / "rotated.mp4"
    run_ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", rotated)
    target = tmp_path / "out.mp4"
    result = convert(rotated, target)
    assert (result.returncode, result.stderr) == (0, "")
    before, after = video(probe(rotated)), video(probe(target))
    assert after["sample_aspect_ratio"] == "4:3"
    assert after["side_data_list"][0]["rotation"] == before["side_data_list"][0]["rotation"]
    assert after["codec_tag_string"] == "hvc1"


@pytest.mark.gpu
@pytest.mark.parametrize(("quality", "scale", "size"), [("denoise-high", 1, (320, 180)), ("ultra", 3, (960, 540))])
def test_quality_and_scale_options(
    quality: str, scale: int, size: tuple[int, int], make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    target = tmp_path / "out.mkv"
    result = convert(make_clip("clip.mkv"), target, "--quality", quality, "--scale", str(scale))
    assert (result.returncode, result.stderr) == (0, "")
    stream = video(probe(target))
    assert (stream["width"], stream["height"]) == size


@pytest.mark.gpu
def test_unsupported_subtitles_leave_no_output(rich_clip: Path, tmp_path: Path) -> None:
    before = sorted(tmp_path.iterdir())
    result = convert(rich_clip, tmp_path / "out.mp4")
    assert result.returncode == 1
    assert result.stderr.startswith("error: ") and ".mkv" in result.stderr
    assert sorted(tmp_path.iterdir()) == before


def test_errors_are_short_messages(tmp_path: Path) -> None:
    missing = convert(tmp_path / "missing.mkv", tmp_path / "out.mkv")
    assert (missing.returncode, missing.stderr.count("\n")) == (1, 1)
    assert "not found" in missing.stderr
    broken = tmp_path / "broken.mkv"
    broken.write_text("not a video")
    result = convert(broken, tmp_path / "out.mkv")
    assert result.returncode == 1
    assert result.stderr.startswith("error: ") and "Traceback" not in result.stderr


@pytest.mark.gpu
def test_profile_sets_the_values_and_options_override_it(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    source, target = make_clip("clip.mkv"), tmp_path / "out.mkv"
    result = convert(source, target, "--profile", "quality", "--scale", "3")
    assert (result.returncode, result.stderr) == (0, "")
    stream = video(probe(target))
    assert (stream["width"], stream["pix_fmt"]) == (960, "yuv420p10le")


@pytest.mark.gpu
def test_ten_bit_output_keeps_the_colour_of_8_bit_input(make_clip: MakeClip, tmp_path: Path) -> None:
    source, target = make_clip("flat.mkv", source=FLAT), tmp_path / "out.mkv"
    assert convert(source, target, "--profile", "quality").returncode == 0
    assert [value / 4 for value in mean_yuv(target)] == pytest.approx(mean_yuv(source), abs=1.0)


def test_unknown_profile_is_an_error(tmp_path: Path) -> None:
    result = convert(tmp_path / "in.mkv", tmp_path / "out.mkv", "--profile", "best")
    assert result.returncode == 1
    assert "balanced" in result.stderr


@pytest.mark.gpu
def test_encoder_quality_changes_the_size_without_a_high_level(
    make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    noisy = "testsrc2=s=640x360:r=60:d=1,noise=alls=12:allf=t"
    source, sizes = make_clip("noisy.mkv", *H264, "-crf", "10", source=noisy), list[int]()
    for cq in ("12", "18", "24"):
        target = tmp_path / f"cq{cq}.mkv"
        assert convert(source, target, "--cq", cq).returncode == 0
        assert video(probe(target))["level"] == 120
        sizes.append(target.stat().st_size)
    assert sizes[0] > sizes[1] * 1.3 > sizes[2] * 1.3 * 1.3

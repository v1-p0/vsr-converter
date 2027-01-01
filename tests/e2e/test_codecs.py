# ABOUTME: End-to-end tests of the output codecs on the GPU and the CPU with the real command.
# ABOUTME: They check codec, size, colour, frame times and HDR10 metadata with ffprobe.
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import MakeClip, Probe, frame_times, key_frames, mean_yuv, run_command

pytestmark = pytest.mark.gpu

CODECS = ("hevc", "h264", "av1")
FLAT = "color=0xC04080:s=320x180:r=24:d=0.5"


def red_difference(path: Path) -> float:
    """Mean difference of V between even and odd columns of the first frame, read as 4:4:4."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-pix_fmt", "yuv444p", "-f", "rawvideo", "-"]
    data = subprocess.run(command, capture_output=True, check=True).stdout
    red = np.frombuffer(data, np.uint8).reshape(3, 180, 320)[2].astype(float)
    return float(red[:, ::2].mean() - red[:, 1::2].mean())


@pytest.mark.parametrize("encoder", ["gpu", "cpu"])
@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("container", ["mkv", "mp4"])
def test_codec_keeps_colour_and_times(
    codec: str, encoder: str, container: str, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("flat.mkv", source=FLAT), tmp_path / f"out.{container}"
    result = run_command("convert", source, target, "--codec", codec, "--encoder", encoder)
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    assert (stream["codec_name"], stream["width"], stream["height"]) == (codec, 640, 360)
    assert (stream["pix_fmt"], stream["color_space"]) == ("yuv420p", "smpte170m")
    assert mean_yuv(target) == pytest.approx(mean_yuv(source), abs=1.5)
    assert frame_times(target) == pytest.approx(frame_times(source), abs=0.0011)


@pytest.mark.parametrize("codec", CODECS)
def test_cpu_encoder_keeps_the_other_streams_and_variable_times(
    codec: str, rich_clip: Path, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    target = tmp_path / "out.mkv"
    result = run_command("convert", rich_clip, target, "--codec", codec, "--encoder", "cpu")
    assert (result.returncode, result.stderr) == (0, "")
    kinds = [stream["codec_type"] for stream in probe(target)["streams"]]
    assert kinds == ["video", "audio", "audio", "subtitle", "attachment"]
    h264 = ("-c:v", "libx264", "-pix_fmt", "yuv420p")
    source = make_clip("vfr.mkv", *h264, "-vf", "select='not(eq(mod(n,5),2))'", "-fps_mode", "vfr")
    options = ("--codec", codec, "--encoder", "cpu", "--overwrite")
    assert run_command("convert", source, target, *options).returncode == 0
    assert frame_times(target) == pytest.approx(frame_times(source), abs=0.0011)


@pytest.mark.parametrize(("codec", "encoder"), [("hevc", "cpu"), ("av1", "gpu"), ("av1", "cpu")])
def test_hdr10_metadata_is_written(codec: str, encoder: str, make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mkv"
    result = run_command(
        *("convert", make_clip("clip.mkv"), target, "--profile", "hdr", "--codec", codec, "--encoder", encoder)
    )
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    assert (stream["pix_fmt"], stream["color_transfer"]) == ("yuv420p10le", "smpte2084")
    for frame in key_frames(target):
        data = {entry["side_data_type"]: entry for entry in frame["side_data_list"]}
        display = data["Mastering display metadata"]
        for key, value in {"max_luminance": 1000, "red_x": 0.68, "green_y": 0.69, "white_point_x": 0.3127}.items():
            top, bottom = map(int, display[key].split("/"))
            assert top / bottom == pytest.approx(value, abs=0.0001)
        assert data["Content light level metadata"]["max_content"] == 1000


def test_output_over_8192_pixels_uses_the_cpu(make_clip: MakeClip, tmp_path: Path, probe: Probe) -> None:
    source, target = make_clip("wide.mkv", source="testsrc2=s=2560x240:r=24:d=0.25"), tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--scale", "4", "--profile", "fast")
    assert result.returncode == 0
    assert result.stderr.count("\n") == 1 and "10240x960" in result.stderr
    stream = probe(target)["streams"][0]
    assert (stream["codec_name"], stream["width"], stream["nb_read_frames"]) == ("hevc", 10240, "6")

    before = sorted(tmp_path.iterdir())
    refused = run_command("convert", source, tmp_path / "gpu.mkv", "--scale", "4", "--encoder", "gpu")
    assert refused.returncode == 1
    assert "--encoder cpu" in refused.stderr
    assert sorted(tmp_path.iterdir()) == before


def test_encoder_quality_changes_the_size_of_every_codec(make_clip: MakeClip, tmp_path: Path) -> None:
    noisy = "testsrc2=s=640x360:r=60:d=0.5,noise=alls=12:allf=t"
    source = make_clip("noisy.mkv", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", source=noisy)
    for codec, encoder in [("h264", "gpu"), ("av1", "gpu"), ("h264", "cpu"), ("av1", "cpu")]:
        sizes = list[int]()
        for cq in ("12", "24"):
            target = tmp_path / f"{codec}-{encoder}-{cq}.mkv"
            options = ("--codec", codec, "--encoder", encoder, "--cq", cq)
            assert run_command("convert", source, target, *options).returncode == 0
            sizes.append(target.stat().st_size)
        assert sizes[0] > sizes[1] * 1.5, (codec, encoder)


@pytest.mark.parametrize(
    ("codec", "chroma", "encoder", "options"),
    [
        ("hevc", "444", "gpu", ()),
        ("hevc", "444", "gpu", ("--profile", "hdr")),
        ("h264", "444", "gpu", ()),
        ("hevc", "444", "cpu", ("--profile", "hdr")),
        ("hevc", "422", "cpu", ()),
        ("h264", "422", "cpu", ()),
        ("h264", "444", "cpu", ()),
    ],
)
def test_chroma_formats(
    codec: str,
    chroma: str,
    encoder: str,
    options: tuple[str, ...],
    make_clip: MakeClip,
    tmp_path: Path,
    probe: Probe,
) -> None:
    source, target = make_clip("flat.mkv", source=FLAT), tmp_path / "out.mkv"
    result = run_command(
        "convert", source, target, "--codec", codec, "--chroma", chroma, "--encoder", encoder, *options
    )
    assert (result.returncode, result.stderr) == (0, "")
    assert probe(target)["streams"][0]["pix_fmt"] == f"yuv{chroma}p" + ("10le" if options else "")
    if not options:
        assert mean_yuv(target) == pytest.approx(mean_yuv(source), abs=1.5)


@pytest.mark.parametrize("chroma", ["420", "444"])
def test_444_keeps_thin_coloured_lines(chroma: str, make_clip: MakeClip, tmp_path: Path) -> None:
    # Columns with a width of one pixel: strong red, then grey.
    lines = "color=gray:s=320x180:r=24:d=0.25,format=yuv444p,geq=lum=128:cb=128:cr='if(mod(X,2),128,208)'"
    source = make_clip("lines.mkv", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", source=lines)
    target = tmp_path / "out.mkv"
    options = ("--quality", "none", "--scale", "1", "--fps", "2x", "--cq", "5", "--chroma", chroma)
    result = run_command("convert", source, target, *options)
    assert (result.returncode, result.stderr) == (0, "")
    difference = red_difference(target)
    assert difference > 70 if chroma == "444" else difference < 10


def test_format_without_gpu_support_uses_the_cpu_or_is_an_error(make_clip: MakeClip, tmp_path: Path) -> None:
    # Only the RTX 50 has 4:2:2 in the encoder.
    from vsr_converter.encoder import gpu_supports

    source, options = make_clip("clip.mkv"), ("--chroma", "422")
    automatic = run_command("convert", source, tmp_path / "auto.mkv", *options)
    gpu_only = run_command("convert", source, tmp_path / "gpu.mkv", *options, "--encoder", "gpu")
    assert automatic.returncode == 0
    if gpu_supports("hevc_nvenc", "nv16", 640, 360):
        assert (automatic.stderr, gpu_only.returncode, gpu_only.stderr) == ("", 0, "")
    else:
        assert "4:2:2" in automatic.stderr and "libx265" in automatic.stderr
        assert gpu_only.returncode == 1 and "--encoder cpu" in gpu_only.stderr

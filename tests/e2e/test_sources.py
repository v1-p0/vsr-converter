# ABOUTME: End-to-end tests for special source formats with the real command and the real GPU.
# ABOUTME: They check the colour of RGB video and the frame times of AVI files in the output.
from itertools import pairwise
from pathlib import Path

import pytest

from tests.conftest import (
    AVI_WITH_B_FRAMES,
    MakeClip,
    Probe,
    frame_times,
    hdr_options,
    key_frames,
    mean_yuv,
    run_command,
)

pytestmark = pytest.mark.gpu

# FFmpeg makes "color" pictures in YUV, so this filter sets the exact RGB values.
FLAT = "color=black:s=320x180:r=24:d=0.5,format=gbrp,geq=r=192:g=64:b=128"


def yuv_of(red: int, green: int, blue: int, bits: int) -> list[float]:
    """BT.709 code values in limited range."""
    r, g, b = red / 255, green / 255, blue / 255
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    codes = [16 + 219 * y, 128 + 224 * (b - y) / 1.8556, 128 + 224 * (r - y) / 1.5748]
    return [code * 2 ** (bits - 8) for code in codes]


@pytest.mark.parametrize(
    ("pixel_format", "chroma", "output_format", "bits"),
    [
        ("gbrp", "420", "yuv420p", 8),
        ("gbrp", "444", "yuv444p", 8),
        ("bgr0", "444", "yuv444p", 8),
        ("gbrp12le", "444", "yuv444p10le", 10),
    ],
)
def test_rgb_source_keeps_its_colour(
    pixel_format: str, chroma: str, output_format: str, bits: int, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source = make_clip("rgb.mkv", "-c:v", "ffv1", "-pix_fmt", pixel_format, source=FLAT)
    target = tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--chroma", chroma)
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    assert (stream["pix_fmt"], stream["color_space"], stream["color_range"]) == (output_format, "bt709", "tv")
    assert mean_yuv(target) == pytest.approx(yuv_of(0xC0, 0x40, 0x80, bits), abs=1.5 * 2 ** (bits - 8))


def test_transparent_source_gives_a_warning(make_clip: MakeClip, tmp_path: Path) -> None:
    source = make_clip("rgba.mkv", "-c:v", "ffv1", "-pix_fmt", "bgra", source=FLAT)
    result = run_command("convert", source, tmp_path / "out.mkv")
    assert result.returncode == 0
    assert result.stderr.count("\n") == 1 and "transparency" in result.stderr


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
@pytest.mark.parametrize(
    "options",
    [
        ("--codec", "hevc"),
        ("--codec", "av1"),
        ("--encoder", "cpu"),
        ("--chroma", "444"),
        ("--quality", "none", "--scale", "1", "--fps", "2x"),
    ],
)
def test_hdr_source_stays_hdr(
    options: tuple[str, ...], transfer: str, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("hdr.mkv", *hdr_options(transfer), source=FLAT), tmp_path / "out.mkv"
    result = run_command("convert", source, target, *options)
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    tags = [stream[key] for key in ("color_space", "color_primaries", "color_transfer", "color_range")]
    assert tags == ["bt2020nc", "bt2020", transfer, "tv"]
    assert stream["pix_fmt"].endswith("10le")
    assert mean_yuv(target) == pytest.approx(mean_yuv(source), abs=6)
    side_data = {entry["side_data_type"]: entry for entry in key_frames(target)[0].get("side_data_list", [])}
    if transfer == "smpte2084":
        display, light = side_data["Mastering display metadata"], side_data["Content light level metadata"]
        assert (light["max_content"], light["max_average"]) == (1200, 300)
        for key, value in {"max_luminance": 4000, "min_luminance": 0.005, "red_x": 0.68, "blue_y": 0.06}.items():
            top, bottom = map(int, display[key].split("/"))
            assert top / bottom == pytest.approx(value, abs=0.0001)
    else:
        assert "Mastering display metadata" not in side_data


def test_truehdr_is_not_used_on_an_hdr_source(make_clip: MakeClip, tmp_path: Path) -> None:
    source = make_clip("hdr.mkv", *hdr_options("smpte2084"), source=FLAT)
    target = tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--profile", "hdr")
    assert result.returncode == 0
    assert result.stderr.count("\n") == 1 and "already HDR" in result.stderr
    assert mean_yuv(target) == pytest.approx(mean_yuv(source), abs=4)


def test_hdr_source_cannot_become_h264(make_clip: MakeClip, tmp_path: Path) -> None:
    source = make_clip("hdr.mkv", *hdr_options("smpte2084"), source=FLAT)
    result = run_command("convert", source, tmp_path / "out.mkv", "--codec", "h264")
    assert result.returncode == 1
    assert "--codec hevc or av1" in result.stderr


@pytest.mark.parametrize("encoder", AVI_WITH_B_FRAMES)
@pytest.mark.parametrize(("options", "rate"), [((), 24), (("--fps", "60"), 60)])
def test_avi_with_b_frames_keeps_an_even_frame_rate(
    options: tuple[str, ...], rate: int, encoder: tuple[str, ...], make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("clip.avi", *encoder), tmp_path / "out.mkv"
    result = run_command("convert", source, target, *options)
    assert (result.returncode, result.stderr) == (0, "")
    times = frame_times(target)
    assert len(times) == pytest.approx(int(probe(source)["streams"][0]["nb_read_frames"]) * rate / 24, abs=1)
    # MKV rounds times to milliseconds.
    assert [end - start for start, end in pairwise(times)] == pytest.approx([1 / rate] * (len(times) - 1), abs=0.0011)

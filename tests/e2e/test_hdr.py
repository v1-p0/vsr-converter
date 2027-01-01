# ABOUTME: End-to-end tests for SDR to HDR10 conversion with the real command and the real GPU.
# ABOUTME: They check the HDR10 tags and metadata that a TV reads, and the brightness of the picture.
from pathlib import Path

import pytest

from tests.conftest import MakeClip, Probe, key_frames, mean_yuv, run_command

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("container", ["mkv", "mp4"])
def test_hdr_only_keeps_the_size_and_writes_hdr10_metadata(
    container: str, make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    # More than 250 frames, so the output has more than one key frame.
    source = make_clip("clip.mkv", source="testsrc2=s=320x180:r=60:d=5")
    target = tmp_path / f"out.{container}"
    result = run_command("convert", source, target, "--profile", "hdr")
    assert (result.returncode, result.stderr) == (0, "")
    stream = probe(target)["streams"][0]
    assert (stream["width"], stream["pix_fmt"], stream["nb_read_frames"]) == (320, "yuv420p10le", "300")
    tags = [stream[key] for key in ("color_space", "color_primaries", "color_transfer", "color_range")]
    assert tags == ["bt2020nc", "bt2020", "smpte2084", "tv"]
    frames = key_frames(target)
    assert len(frames) > 1
    for frame in frames:
        data = {entry["side_data_type"]: entry for entry in frame["side_data_list"]}
        assert data["Mastering display metadata"]["max_luminance"] == "10000000/10000"
        assert data["Mastering display metadata"]["red_x"] == "34000/50000"
        assert data["Content light level metadata"]["max_content"] == 1000


@pytest.mark.parametrize(("peak", "luma"), [(1000, 723), (400, 635)])
def test_white_reaches_the_chosen_peak(peak: int, luma: int, make_clip: MakeClip, tmp_path: Path) -> None:
    source, target = make_clip("white.mkv", source="color=white:s=320x180:r=24:d=0.25"), tmp_path / "out.mkv"
    assert run_command("convert", source, target, "--profile", "hdr", "--hdr-peak", str(peak)).returncode == 0
    # PQ code of the peak in 10-bit limited range. White has no colour, so U and V stay in the middle.
    assert mean_yuv(target) == pytest.approx([luma, 512, 512], abs=6)


def test_vsr_and_hdr_work_together(rich_clip: Path, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "out.mkv"
    result = run_command("convert", rich_clip, target, "--hdr", "--hdr-peak", "600")
    assert (result.returncode, result.stderr) == (0, "")
    streams = probe(target)["streams"]
    assert [s["codec_type"] for s in streams] == ["video", "audio", "audio", "subtitle", "attachment"]
    assert (streams[0]["width"], streams[0]["color_transfer"]) == (640, "smpte2084")
    data = {entry["side_data_type"]: entry for entry in key_frames(target)[0]["side_data_list"]}
    assert data["Content light level metadata"]["max_content"] == 600


def test_no_hdr_option_turns_off_the_profile_value(make_clip: MakeClip, tmp_path: Path) -> None:
    result = run_command("convert", make_clip("clip.mkv"), tmp_path / "out.mkv", "--profile", "hdr", "--no-hdr")
    assert result.returncode == 1
    assert "--hdr" in result.stderr

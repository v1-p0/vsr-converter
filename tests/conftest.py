# ABOUTME: Shared pytest fixtures: generates small test videos with the FFmpeg command line.
# ABOUTME: Also gives helpers to inspect media files with ffprobe.
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

Probe = Callable[[Path], dict[str, Any]]
MakeClip = Callable[..., Path]

SUBTITLES = "1\n00:00:00,100 --> 00:00:00,400\nAhoj\n\n2\n00:00:00,500 --> 00:00:00,900\nSvete\n"
CHAPTERS = """;FFMETADATA1
title=Rich clip
[CHAPTER]
TIMEBASE=1/1000
START=0
END=500
title=One
[CHAPTER]
TIMEBASE=1/1000
START=500
END=1000
title=Two
"""


def hdr_options(transfer: str) -> tuple[str, ...]:
    """Encoder options for an HDR clip. PQ ("smpte2084") also gets HDR10 metadata."""
    params = f"log-level=error:colorprim=bt2020:transfer={transfer}:colormatrix=bt2020nc"
    if transfer == "smpte2084":
        display = "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(40000000,50)"
        params += f":hdr10=1:master-display={display}:max-cll=1200,300"
    return ("-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", params)


def interlaced_options(*encoder: str) -> tuple[str, ...]:
    """Encoder options that turn a clip into interlaced video with half the frame rate."""
    codec = encoder or ("-c:v", "libx264", "-x264-params", "tff=1", "-pix_fmt", "yuv420p", "-crf", "12")
    return ("-vf", "interlace=scan=tff:lowpass=off", "-flags", "+ilme+ildct", *codec)


# Encoder options for AVI files whose frames are not stored in display order. libxvid packs two frames into one packet.
AVI_WITH_B_FRAMES = [("-c:v", "libxvid", "-bf", "1"), ("-c:v", "libx264", "-pix_fmt", "yuv420p")]

COMMAND = Path(sys.executable).with_name("vsr-converter")


def run_command(*args: str | Path, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run the installed command without the profiles file of the person who runs the tests."""
    env = {**os.environ, "XDG_CONFIG_HOME": "/nonexistent", **environment}
    return subprocess.run([str(COMMAND), *map(str, args)], capture_output=True, text=True, timeout=120, env=env)


def run_ffmpeg(*args: str | Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def mean_yuv(path: Path) -> list[float]:
    """Mean Y, U and V code values of the first frame, without a colour conversion."""
    command = ["ffprobe", "-v", "error", "-f", "lavfi", "-i", f"movie={path},signalstats", "-read_intervals", "%+#1"]
    tags = "frame_tags=lavfi.signalstats.YAVG,lavfi.signalstats.UAVG,lavfi.signalstats.VAVG"
    result = subprocess.run([*command, "-show_entries", tags, "-of", "csv=p=0"], capture_output=True, text=True)
    return [float(value) for value in result.stdout.strip().split(",")]


def frame_times(path: Path) -> list[float]:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0"]
    result = subprocess.run([*command, str(path)], capture_output=True, text=True, check=True)
    return [float(line.strip(",")) for line in result.stdout.split()]


def key_frames(path: Path) -> list[dict[str, Any]]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_frames",
        "-of",
        "json",
    ]
    result = subprocess.run([*command, str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)["frames"]


@pytest.fixture
def probe() -> Probe:
    def run(path: Path) -> dict[str, Any]:
        command = ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-show_chapters"]
        result = subprocess.run([*command, "-of", "json", str(path)], check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    return run


@pytest.fixture
def make_clip(tmp_path: Path) -> MakeClip:
    """Make a one-second clip from an FFmpeg source filter with the given encoder options."""

    def make(name: str, *options: str, source: str = "testsrc2=s=320x180:r=24:d=1") -> Path:
        path = tmp_path / name
        run_ffmpeg("-f", "lavfi", "-i", source, *(options or ("-c:v", "libx264", "-pix_fmt", "yuv420p")), path)
        return path

    return make


@pytest.fixture
def rich_clip(tmp_path: Path) -> Path:
    """MKV with two audio tracks, forced subtitles, chapters, a font attachment and a title."""
    (tmp_path / "s.srt").write_text(SUBTITLES)
    (tmp_path / "c.txt").write_text(CHAPTERS)
    (tmp_path / "font.ttf").write_bytes(b"font data")
    path = tmp_path / "rich.mkv"
    run_ffmpeg(
        *("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=1"),
        *("-f", "lavfi", "-i", "sine=440:d=1", "-f", "lavfi", "-i", "sine=880:d=1"),
        *("-i", tmp_path / "s.srt", "-i", tmp_path / "c.txt"),
        *("-map", "0", "-map", "1", "-map", "2", "-map", "3", "-map_metadata", "4"),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "srt"),
        *("-metadata:s:a:0", "language=cze", "-metadata:s:a:1", "language=eng"),
        *("-metadata:s:a:1", "title=Commentary", "-disposition:a:1", "comment"),
        *("-metadata:s:s:0", "language=cze", "-disposition:s:0", "forced"),
        *("-attach", tmp_path / "font.ttf", "-metadata:s:t", "mimetype=font/ttf"),
        path,
    )
    return path

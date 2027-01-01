# ABOUTME: End-to-end tests for frame generation at 8K with the real command and the real GPU.
# ABOUTME: On a GPU with little memory the tool must choose a plan that fits, and tell it if the result changes.
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.conftest import MakeClip, Probe, run_command

pytestmark = pytest.mark.gpu

H264 = ("-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p")


@pytest.mark.parametrize(
    ("size", "options"),
    [
        ("3840x2160", ()),
        ("3840x2160", ("--profile", "quality", "--hdr")),
        ("7680x4320", ("--quality", "none", "--scale", "1")),
        ("7680x4320", ("--quality", "none", "--scale", "1", "--hdr")),
    ],
)
def test_frame_generation_at_8k(
    size: str, options: tuple[str, ...], make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("clip.mkv", *H264, source=f"testsrc2=s={size}:r=24:d=0.7"), tmp_path / "out.mkv"
    result = run_command("convert", source, target, *options, "--fps", "2x")
    assert result.returncode == 0, result.stderr
    assert all(line.startswith("warning: ") and "memory" in line for line in result.stderr.splitlines())
    stream = probe(target)["streams"][0]
    assert (stream["width"], stream["height"], stream["nb_read_frames"]) == (7680, 4320, "34")


@pytest.fixture
def little_free_memory() -> Iterator[None]:
    """Another program that leaves 7550 MB of GPU memory. The plan of the test then fits, but not with the reserve."""
    program = (
        "import sys, cupy as cp\n"
        "block = cp.zeros(max(cp.cuda.Device().mem_info[0] - 7550 * 2**20, 1), cp.uint8)\n"
        "cp.cuda.Device().synchronize()\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    )
    with subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        assert process.stdout and process.stdout.readline() == b"ready\n"
        yield
        process.communicate()


@pytest.mark.usefixtures("little_free_memory")
def test_frame_generation_at_8k_with_only_just_sufficient_memory(
    make_clip: MakeClip, tmp_path: Path, probe: Probe
) -> None:
    source, target = make_clip("clip.mkv", *H264, source="testsrc2=s=3840x2160:r=24:d=0.7"), tmp_path / "out.mkv"
    result = run_command("convert", source, target, "--profile", "quality", "--hdr", "--fps", "2x")
    assert result.returncode == 0, result.stderr
    assert "only just" in result.stderr and len(result.stderr.splitlines()) == 1
    assert probe(target)["streams"][0]["nb_read_frames"] == "34"

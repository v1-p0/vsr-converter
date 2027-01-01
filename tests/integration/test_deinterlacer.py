# ABOUTME: Integration tests for the deinterlacer: number of pictures, their times and the picture itself.
# ABOUTME: They run the FFmpeg filter on made-up frames. These tests need no GPU.
from fractions import Fraction

import numpy as np
import pytest
from av.video.frame import VideoFrame

from tests.conftest import MakeClip, interlaced_options
from vsr_converter.deinterlacer import Deinterlacer
from vsr_converter.source import probe_source

TICK = Fraction(1, 1000)


def run(mode: str, frames: list[VideoFrame]) -> list[VideoFrame]:
    deinterlacer = Deinterlacer(mode, TICK)
    result = [picture for frame in frames for picture in deinterlacer.push(frame)]
    return result + deinterlacer.finish()


def interlaced_frames(make_clip: MakeClip) -> list[VideoFrame]:
    import av

    with av.open(make_clip("i.mkv", *interlaced_options(), source="testsrc2=s=320x240:r=50:d=0.4")) as container:
        return list(container.decode(video=0))


@pytest.mark.parametrize(("mode", "step", "count"), [("double", 20, 20), ("single", 40, 10)])
def test_times_of_the_pictures(mode: str, step: int, count: int, make_clip: MakeClip) -> None:
    frames = interlaced_frames(make_clip)
    assert len(frames) == 10 and all(frame.interlaced_frame for frame in frames)
    pictures = run(mode, frames)
    times = [float(picture.time or 0) for picture in pictures]
    assert times == pytest.approx([step * n / 1000 for n in range(count)])


def test_progressive_frames_pass_unchanged() -> None:
    data = np.random.default_rng(1).integers(16, 235, (360, 320), np.uint8)
    frames: list[VideoFrame] = []
    for number in range(5):
        frame = VideoFrame.from_ndarray(data, format="yuv420p")
        frame.pts, frame.time_base = number * 40, TICK
        frames.append(frame)
    pictures = run("double", frames)
    assert len(pictures) == 5
    assert all((picture.to_ndarray() == data).all() for picture in pictures)


def test_interlaced_source_is_found(make_clip: MakeClip) -> None:
    source = "testsrc2=s=320x240:r=50:d=0.4"
    assert probe_source(make_clip("i.mkv", *interlaced_options(), source=source)).interlaced
    assert not probe_source(make_clip("p.mkv", source=source)).interlaced

# ABOUTME: Unit tests for the choice of the codec level from picture size and frame rate.
# ABOUTME: These tests need no GPU.
from fractions import Fraction

import pytest

from vsr_converter.level import choose_level


@pytest.mark.parametrize(
    ("codec", "width", "height", "rate", "level", "kilobits"),
    [
        ("hevc", 640, 360, 24, "4.0", 30_000),
        ("hevc", 1280, 720, 60, "4.0", 30_000),
        ("hevc", 1920, 1080, Fraction(30000, 1001), "4.0", 30_000),
        ("hevc", 1920, 1080, 60, "4.1", 50_000),
        ("hevc", 3840, 2160, 24, "5.0", 100_000),
        ("hevc", 3840, 2160, 60, "5.1", 160_000),
        ("hevc", 3840, 2160, 120, "5.2", 240_000),
        ("hevc", 7680, 4320, 30, "6.0", 240_000),
        ("hevc", 8192, 8192, 240, "6.2", 800_000),
        ("h264", 1920, 1080, 30, "4.0", 25_000),
        ("h264", 1920, 1080, 60, "4.2", 62_500),
        ("h264", 3840, 2160, 30, "5.1", 300_000),
        ("h264", 3840, 2160, 60, "5.2", 300_000),
        ("av1", 1920, 1080, 30, "4.0", 30_000),
        ("av1", 1920, 1080, 60, "4.1", 50_000),
        ("av1", 3840, 2160, 60, "5.1", 160_000),
        ("av1", 7680, 4320, 60, "6.1", 480_000),
    ],
)
def test_lowest_level_that_fits(
    codec: str, width: int, height: int, rate: Fraction | int, level: str, kilobits: int
) -> None:
    assert choose_level(codec, width, height, rate) == (level, kilobits * 1_000)

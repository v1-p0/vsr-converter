# ABOUTME: Unit tests for the conversion settings and the rules that combine quality and scale.
# ABOUTME: These tests need no GPU.
import pytest

from vsr_converter.errors import ConversionError
from vsr_converter.settings import Settings


def test_defaults() -> None:
    settings = Settings()
    assert (settings.quality, settings.scale, settings.cq) == ("high", 2, 19)


@pytest.mark.parametrize("quality", ["denoise-high", "deblur-low"])
def test_restoration_needs_scale_1(quality: str) -> None:
    assert Settings(quality=quality, scale=1).scale == 1
    with pytest.raises(ConversionError, match="--scale 1"):
        Settings(quality=quality, scale=2)


def test_upscaling_needs_scale_above_1() -> None:
    with pytest.raises(ConversionError, match="--scale 2"):
        Settings(quality="high", scale=1)


@pytest.mark.parametrize(
    "options",
    [
        {"quality": "best"},
        {"scale": 5},
        {"cq": 52},
        {"cq": 0},
        {"preset": "p8"},
        {"hdr_peak": 399},
        {"hdr_contrast": 201},
        {"codec": "vp9"},
        {"encoder": "tpu"},
        {"chroma": "411"},
        {"deinterlace": "triple"},
    ],
)
def test_values_out_of_range_are_rejected(options: dict[str, object]) -> None:
    with pytest.raises(ConversionError):
        Settings(**options)  # pyright: ignore[reportArgumentType]


def test_no_vsr_needs_another_effect_at_the_same_size() -> None:
    assert Settings(quality="none", scale=1, hdr=True).hdr
    assert Settings(quality="none", scale=1, fps="2x").fps == "2x"
    with pytest.raises(ConversionError, match="--hdr"):
        Settings(quality="none", scale=1)
    with pytest.raises(ConversionError, match="--scale 1"):
        Settings(quality="none", scale=2, hdr=True)


def test_h264_cannot_hold_hdr() -> None:
    with pytest.raises(ConversionError, match="--codec hevc or av1"):
        Settings(codec="h264", hdr=True)


@pytest.mark.parametrize("chroma", ["422", "444"])
def test_av1_has_only_420(chroma: str) -> None:
    assert Settings(chroma=chroma).chroma == chroma
    with pytest.raises(ConversionError, match="--chroma 420"):
        Settings(codec="av1", chroma=chroma)

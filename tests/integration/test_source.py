# ABOUTME: Integration tests for the check of the source video: colour, chroma type and special formats.
# ABOUTME: They read real files that FFmpeg makes. These tests need no GPU.
import pytest

from tests.conftest import MakeClip, hdr_options
from vsr_converter.errors import ConversionError
from vsr_converter.source import RGB, check_dolby_vision, probe_source

FFV1 = ("-c:v", "ffv1", "-pix_fmt")


@pytest.mark.parametrize(
    ("options", "chroma", "bits", "on_gpu"),
    [
        (("-c:v", "libx264", "-pix_fmt", "yuv420p"), "420", 8, True),
        (("-c:v", "libx264", "-pix_fmt", "yuv422p10le"), "422", 10, False),
        ((*FFV1, "yuv444p"), "444", 8, False),
        ((*FFV1, "yuv411p"), "422", 8, False),
        ((*FFV1, "gbrp"), RGB, 8, False),
        ((*FFV1, "gbrp10le"), RGB, 10, False),
        ((*FFV1, "gbrp16le"), RGB, 10, False),
        (("-c:v", "gif"), RGB, 8, False),
    ],
)
def test_format_of_the_source(
    options: tuple[str, ...], chroma: str, bits: int, on_gpu: bool, make_clip: MakeClip
) -> None:
    source = probe_source(make_clip("clip.gif" if "gif" in options else "clip.mkv", *options))
    assert (source.chroma, source.spec.bit_depth, source.on_gpu) == (chroma, bits, on_gpu)


def test_rgb_is_stored_as_bt709_in_limited_range(make_clip: MakeClip) -> None:
    source = probe_source(make_clip("clip.mkv", *FFV1, "gbrp"))
    assert (source.spec.matrix, source.spec.color_range) == (1, 1)
    assert source.warnings == ()


@pytest.mark.parametrize("pixel_format", ["bgra", "yuva420p"])
def test_transparency_gives_a_warning(pixel_format: str, make_clip: MakeClip) -> None:
    source = probe_source(make_clip("clip.mkv", *FFV1, pixel_format))
    assert len(source.warnings) == 1 and "transparency" in source.warnings[0]


def test_hdr_metadata_of_the_source_is_read(make_clip: MakeClip) -> None:
    source = probe_source(make_clip("hdr.mkv", *hdr_options("smpte2084")))
    assert source.spec.is_hdr
    assert source.hdr.display == (13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450, 40_000_000, 50)
    assert source.hdr.light == (1200, 300)
    assert source.warnings == ()


def dolby_vision(profile: int, compatibility: int) -> bytes:
    """AVDOVIDecoderConfigurationRecord: version, profile, level, three flags, base layer compatibility."""
    return bytes([1, 0, profile, 6, 1, 0, 1, compatibility, 0])


def test_dolby_vision_without_normal_colours_is_an_error() -> None:
    check_dolby_vision(None)
    check_dolby_vision(dolby_vision(8, 1))
    with pytest.raises(ConversionError, match="Dolby Vision"):
        check_dolby_vision(dolby_vision(5, 0))

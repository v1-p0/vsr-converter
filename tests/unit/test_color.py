# ABOUTME: Unit tests for colour description: matrix choice, code value ranges and HDR detection.
# ABOUTME: These tests need no GPU.
import pytest

from vsr_converter.color import HDR10, ColorSpec, check_hdr_source, resolve_color
from vsr_converter.errors import ConversionError


def test_tagged_matrix_and_range_are_kept() -> None:
    spec = resolve_color(matrix=1, color_range=2, primaries=1, transfer=1, height=480, bit_depth=8)
    assert spec == ColorSpec(matrix=1, color_range=2, primaries=1, transfer=1, bit_depth=8)


@pytest.mark.parametrize(("height", "matrix"), [(480, 6), (576, 6), (720, 1), (1080, 1)])
def test_untagged_matrix_follows_the_source_height(height: int, matrix: int) -> None:
    spec = resolve_color(matrix=2, color_range=0, primaries=2, transfer=2, height=height, bit_depth=8)
    assert (spec.matrix, spec.color_range) == (matrix, 1)


def test_limited_range_scales_with_bit_depth() -> None:
    spec = ColorSpec(matrix=1, color_range=1, primaries=1, transfer=1, bit_depth=10)
    assert (spec.luma_offset, spec.luma_scale, spec.chroma_offset, spec.chroma_scale) == (64, 876, 512, 896)


def test_full_range_uses_all_codes() -> None:
    spec = ColorSpec(matrix=1, color_range=2, primaries=1, transfer=1, bit_depth=8)
    assert (spec.luma_offset, spec.luma_scale, spec.chroma_offset, spec.chroma_scale) == (0, 255, 128, 255)


@pytest.mark.parametrize("transfer", [16, 18])
def test_hdr_colours_are_kept(transfer: int) -> None:
    spec = resolve_color(matrix=9, color_range=1, primaries=9, transfer=transfer, height=2160, bit_depth=10)
    assert spec == ColorSpec(matrix=9, color_range=1, primaries=9, transfer=transfer, bit_depth=10)
    assert spec.is_hdr and not ColorSpec(9, 1, 9, 14, 10).is_hdr


def test_untagged_matrix_of_hdr_video_is_bt2020() -> None:
    assert resolve_color(matrix=2, color_range=1, primaries=9, transfer=16, height=480, bit_depth=10).matrix == 9


def test_unknown_matrix_is_rejected() -> None:
    with pytest.raises(ConversionError, match="matrix"):
        resolve_color(matrix=8, color_range=1, primaries=1, transfer=1, height=1080, bit_depth=8)


def test_hdr10_uses_bt2020_and_pq() -> None:
    assert (HDR10.matrix, HDR10.primaries, HDR10.transfer, HDR10.color_range, HDR10.bit_depth) == (9, 9, 16, 1, 10)


@pytest.mark.parametrize("primaries", [1, 2, 5, 6])
def test_normal_sdr_colours_can_become_hdr(primaries: int) -> None:
    check_hdr_source(ColorSpec(matrix=1, color_range=1, primaries=primaries, transfer=1, bit_depth=8))


@pytest.mark.parametrize("primaries", [9, 12])
def test_wide_gamut_sdr_cannot_become_hdr(primaries: int) -> None:
    with pytest.raises(ConversionError, match=r"BT\.709"):
        check_hdr_source(ColorSpec(matrix=9, color_range=1, primaries=primaries, transfer=1, bit_depth=10))

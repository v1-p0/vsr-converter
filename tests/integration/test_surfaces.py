# ABOUTME: Integration tests for the GPU colour conversion between YUV surfaces and RGB images.
# ABOUTME: They compare the kernels with exact reference values computed in NumPy.
from typing import Any

import numpy as np
import pytest

from vsr_converter.color import ColorSpec

pytestmark = pytest.mark.gpu

LUMA_WEIGHTS = {1: (0.2126, 0.0722), 6: (0.299, 0.114), 9: (0.2627, 0.0593)}


@pytest.mark.parametrize("bit_depth", [8, 10])
@pytest.mark.parametrize("color_range", [1, 2])
@pytest.mark.parametrize("matrix", [1, 6, 9])
@pytest.mark.parametrize(("chroma_type", "shape"), [("420", (2, 3, 2)), ("422", (4, 3, 2)), ("444", (4, 6, 2))])
def test_known_colour_converts_both_ways(
    chroma_type: str, shape: tuple[int, ...], matrix: int, color_range: int, bit_depth: int
) -> None:
    import cupy as cp

    from vsr_converter.surfaces import rgb_to_yuv, yuv_to_rgb

    spec = ColorSpec(matrix=matrix, color_range=color_range, primaries=1, transfer=1, bit_depth=bit_depth)
    red, green, blue = 0.8, 0.3, 0.5
    kr, kb = LUMA_WEIGHTS[matrix]
    y = kr * red + (1 - kr - kb) * green + kb * blue
    u, v = (blue - y) / (2 * (1 - kb)), (red - y) / (2 * (1 - kr))
    shift = 6 if bit_depth == 10 else 0
    expected = [
        round(spec.luma_offset + spec.luma_scale * y),
        round(spec.chroma_offset + spec.chroma_scale * u),
        round(spec.chroma_offset + spec.chroma_scale * v),
    ]
    rgb = cp.empty((3, 4, 6), cp.float32)
    rgb[0], rgb[1], rgb[2] = red, green, blue

    luma, chroma = rgb_to_yuv(rgb, spec, chroma_type)
    assert luma.shape == (4, 6) and chroma.shape == shape
    assert (cp.asnumpy(luma) >> shift == expected[0]).all()
    assert (cp.asnumpy(chroma) >> shift == expected[1:]).all()

    back = cp.asnumpy(yuv_to_rgb(luma, chroma, spec))
    assert np.allclose(back.reshape(3, -1).T, [red, green, blue], atol=2.5 / (2**bit_depth - 1))


def test_chroma_is_interpolated_from_left_sited_samples() -> None:
    import cupy as cp

    from vsr_converter.surfaces import yuv_to_rgb

    spec = ColorSpec(matrix=1, color_range=2, primaries=1, transfer=1, bit_depth=8)
    luma = cp.full((2, 4), 128, cp.uint8)
    chroma = cp.full((1, 2, 2), 128, cp.uint8)
    chroma[0, 1, 1] = 168
    red = cp.asnumpy(yuv_to_rgb(luma, chroma, spec))[0, 0]
    step = 1.5748 * 40 / 255
    assert np.allclose(red - red[0], [0, step / 2, step, step], atol=1e-4)


def test_444_keeps_the_colour_of_each_pixel_and_422_of_each_row() -> None:
    import cupy as cp

    from vsr_converter.surfaces import rgb_to_yuv, yuv_to_rgb

    spec = ColorSpec(matrix=1, color_range=2, primaries=1, transfer=1, bit_depth=10)
    pixels = cp.random.random((3, 16, 32)).astype(cp.float32)
    assert cp.allclose(yuv_to_rgb(*rgb_to_yuv(pixels, spec, "444"), spec), pixels, atol=2.5 / 1023)
    rows = cp.broadcast_to(cp.random.random((3, 16, 1)).astype(cp.float32), (3, 16, 32)).copy()
    assert cp.allclose(yuv_to_rgb(*rgb_to_yuv(rows, spec, "422"), spec), rows, atol=2.5 / 1023)


@pytest.mark.parametrize("bit_depth", [8, 10])
@pytest.mark.parametrize("chroma_type", ["420", "422", "444"])
def test_frame_in_system_memory_keeps_every_value(chroma_type: str, bit_depth: int) -> None:
    import cupy as cp

    from vsr_converter.surfaces import frame_to_surfaces, rgb_to_yuv, surfaces_to_host_frame

    spec = ColorSpec(matrix=1, color_range=1, primaries=1, transfer=1, bit_depth=bit_depth)
    luma, chroma = rgb_to_yuv(cp.random.random((3, 64, 96)).astype(cp.float32), spec, chroma_type)
    frame = surfaces_to_host_frame(luma, chroma, spec, f"yuv{chroma_type}p" + ("10le" if bit_depth == 10 else ""))
    luma_back, chroma_back = frame_to_surfaces(frame, spec, chroma_type)
    assert (luma_back == luma).all() and (chroma_back == chroma).all()


def test_packed_10_bit_keeps_every_code() -> None:
    import cupy as cp

    from vsr_converter.surfaces import pack_rgb10, unpack_rgb10

    codes = cp.arange(1024, dtype=cp.float32).reshape(1, 32, 32) / 1023
    rgb = cp.concatenate([codes, codes[:, ::-1], codes[:, :, ::-1]])
    packed = pack_rgb10(rgb)
    assert packed.dtype == cp.uint32
    assert int(packed[0, 1]) & 1023 == 1
    assert cp.allclose(unpack_rgb10(packed), rgb, atol=1e-6)


@pytest.mark.parametrize(("name", "bit_depth"), [("rgb24", 8), ("bgra", 8), ("rgb48le", 10)])
def test_rgb_frame_keeps_every_value(name: str, bit_depth: int) -> None:
    import cupy as cp
    from av.video.frame import VideoFrame

    from vsr_converter.surfaces import rgb_frame_to_rgb

    top, dtype = (256, np.uint8) if bit_depth == 8 else (1024, np.uint16)
    values = np.random.default_rng(1).integers(0, top, (64, 96, 4 if name == "bgra" else 3), dtype)
    # 16-bit formats repeat the upper bits below, so that white stays white.
    stored: Any = values if bit_depth == 8 else (values << 6 | values >> 4)
    rgb = cp.asnumpy(rgb_frame_to_rgb(VideoFrame.from_ndarray(stored, format=name), bit_depth))
    expected = values[..., [2, 1, 0]] if name == "bgra" else values
    assert np.allclose(rgb.transpose(1, 2, 0), expected / (top - 1), atol=(1.01 if bit_depth == 10 else 0.01) / top)


@pytest.mark.parametrize("chroma_type", ["420", "422", "444"])
def test_packed_conversion_in_bands_gives_the_same_values(chroma_type: str) -> None:
    import cupy as cp

    from vsr_converter.surfaces import BAND_ROWS, pack_rgb10, rgb_to_yuv, unpack_rgb10, yuv_to_packed, yuv_to_rgb

    spec = ColorSpec(matrix=1, color_range=1, primaries=1, transfer=1, bit_depth=10)
    packed = pack_rgb10(cp.random.random((3, BAND_ROWS * 2 + 6, 64)).astype(cp.float32))
    luma, chroma = rgb_to_yuv(packed, spec, chroma_type)
    whole_luma, whole_chroma = rgb_to_yuv(unpack_rgb10(packed), spec, chroma_type)
    assert (luma == whole_luma).all() and (chroma == whole_chroma).all()
    assert (yuv_to_packed(luma, chroma, spec) == pack_rgb10(yuv_to_rgb(luma, chroma, spec))).all()

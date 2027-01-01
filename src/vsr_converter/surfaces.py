# pyright: basic
# ABOUTME: Moves video frames between FFmpeg and CuPy and converts YUV surfaces to RGB and back.
# ABOUTME: All work stays in GPU memory, except for frames that FFmpeg decoded on the CPU.
from typing import Any

import av
import cupy as cp
import numpy as np
from av.video.frame import CudaContext

from vsr_converter.color import ColorSpec

# With less chroma than luma, chroma samples sit on even luma columns (MPEG "left" siting).
# In 4:2:0 they also sit halfway between two luma rows.
# step_x and step_y are the luma columns and rows for one chroma sample.
_YUV_TO_RGB = cp.ElementwiseKernel(
    "raw T luma, raw T chroma, int32 width, int32 chroma_width, int32 chroma_height,"
    "int32 step_x, int32 step_y, int32 first_row, int32 shift,"
    "float32 y0, float32 ys, float32 c0, float32 cs, float32 kr, float32 kb",
    "float32 red, float32 green, float32 blue",
    """
    int row = first_row + i / width, col = i % width;
    int x0 = col / step_x, x1 = min(x0 + 1, chroma_width - 1);
    int above = row, below = row;
    float fx = (col % step_x) * 0.5f, fy = 0;
    if (step_y == 2) {
        above = max((row + 1) / 2 - 1, 0), below = min((row + 1) / 2, chroma_height - 1);
        fy = (row & 1) ? 0.25f : 0.75f;
    }
    float uv[2];
    for (int k = 0; k < 2; k++) {
        float top = (chroma[(above * chroma_width + x0) * 2 + k] >> shift) * (1 - fx)
            + (chroma[(above * chroma_width + x1) * 2 + k] >> shift) * fx;
        float bottom = (chroma[(below * chroma_width + x0) * 2 + k] >> shift) * (1 - fx)
            + (chroma[(below * chroma_width + x1) * 2 + k] >> shift) * fx;
        uv[k] = (top * (1 - fy) + bottom * fy - c0) / cs;
    }
    float y = ((luma[row * width + col] >> shift) - y0) / ys;
    float r = y + 2 * (1 - kr) * uv[1], b = y + 2 * (1 - kb) * uv[0];
    float g = (y - kr * r - kb * b) / (1 - kr - kb);
    red = fminf(fmaxf(r, 0), 1);
    green = fminf(fmaxf(g, 0), 1);
    blue = fminf(fmaxf(b, 0), 1);
    """,
    "yuv_to_rgb",
)
_RGB_TO_LUMA = cp.ElementwiseKernel(
    "float32 r, float32 g, float32 b, int32 shift, float32 y0, float32 ys, float32 kr, float32 kb, T like",
    "T luma",
    "luma = (T)((int)(y0 + ys * (kr * r + (1 - kr - kb) * g + kb * b) + 0.5f) << shift)",
    "rgb_to_luma",
)
_RGB_TO_CHROMA = cp.ElementwiseKernel(
    "raw float32 rgb, int32 width, int32 height, int32 step_x, int32 step_y,"
    "int32 shift, float32 top, float32 c0, float32 cs,"
    "float32 kr, float32 kb, T like",
    "T chroma",
    """
    int pair = i / 2, chroma_width = width / step_x;
    int row = pair / chroma_width * step_y, col = pair % chroma_width * step_x;
    float sum[3] = {0, 0, 0};
    int side = step_x - 1;
    for (int dy = 0; dy < step_y; dy++) {
        for (int dx = -side; dx <= side; dx++) {
            int p = (row + dy) * width + max(col + dx, 0);
            float weight = (side == 0 ? 1.0f : dx == 0 ? 0.5f : 0.25f) / step_y;
            for (int k = 0; k < 3; k++) sum[k] += weight * rgb[p + k * width * height];
        }
    }
    float y = kr * sum[0] + (1 - kr - kb) * sum[1] + kb * sum[2];
    float value = (i & 1) ? (sum[0] - y) / (2 * (1 - kr)) : (sum[2] - y) / (2 * (1 - kb));
    chroma = (T)((int)fminf(fmaxf(c0 + cs * value + 0.5f, 0), top) << shift);
    """,
    "rgb_to_chroma",
)
_PACK_RGB10 = cp.ElementwiseKernel(
    "float32 r, float32 g, float32 b",
    "uint32 packed",
    """
    #define CODE(v) ((unsigned int)(fminf(fmaxf(v, 0), 1) * 1023 + 0.5f))
    packed = CODE(r) | CODE(g) << 10 | CODE(b) << 20 | 3u << 30;
    """,
    "pack_rgb10",
)
_UNPACK_RGB10 = cp.ElementwiseKernel(
    "uint32 packed",
    "float32 r, float32 g, float32 b",
    "r = (packed & 1023) / 1023.0f; g = (packed >> 10 & 1023) / 1023.0f; b = (packed >> 20 & 1023) / 1023.0f",
    "unpack_rgb10",
)


# Packed images are converted in bands, because all their floats together need three times the memory.
BAND_ROWS = 512
# Chroma type -> luma columns and rows for one chroma sample.
_CHROMA_STEPS = {"420": (2, 2), "422": (2, 1), "444": (1, 1)}


class _PlaneAdapter:
    """Lets CuPy import a PyAV plane: PyAV accepts only stream=None and no newer DLPack arguments."""

    def __init__(self, plane: Any) -> None:
        self._plane = plane

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._plane.__dlpack_device__()

    def __dlpack__(self, **_: Any) -> Any:
        return self._plane.__dlpack__(stream=None)


def _shift(spec: ColorSpec) -> int:
    # 10-bit surfaces keep the value in the upper bits of a 16-bit word.
    return 6 if spec.bit_depth == 10 else 0


def yuv_to_rgb(luma: cp.ndarray, chroma: cp.ndarray, spec: ColorSpec, rows: slice | None = None) -> cp.ndarray:
    """Convert a (H, W) luma and a chroma surface with U and V pairs to (3, H, W) floats from 0 to 1.

    With `rows`, the result has only these rows.
    """
    height, width = luma.shape
    first, last, _ = (rows or slice(None)).indices(height)
    steps = 1 if chroma.shape[1] == width else 2, 1 if chroma.shape[0] == height else 2
    rgb = cp.empty((3, last - first, width), cp.float32)
    _YUV_TO_RGB(
        *(
            cp.ascontiguousarray(luma),
            cp.ascontiguousarray(chroma),
            width,
            chroma.shape[1],
            chroma.shape[0],
            *steps,
            first,
        ),
        *(_shift(spec), spec.luma_offset, spec.luma_scale, spec.chroma_offset, spec.chroma_scale, *spec.weights),
        *rgb,
    )
    return rgb


def yuv_to_packed(luma: cp.ndarray, chroma: cp.ndarray, spec: ColorSpec) -> cp.ndarray:
    """Convert surfaces to packed 10-bit values."""
    luma, chroma = cp.ascontiguousarray(luma), cp.ascontiguousarray(chroma)
    packed = cp.empty(luma.shape, cp.uint32)
    for rows in _bands(luma.shape[0]):
        packed[rows] = pack_rgb10(yuv_to_rgb(luma, chroma, spec, rows))
    return packed


def _bands(height: int) -> list[slice]:
    return [slice(top, min(top + BAND_ROWS, height)) for top in range(0, height, BAND_ROWS)]


def rgb_to_yuv(image: cp.ndarray, spec: ColorSpec, chroma_type: str = "420") -> tuple[cp.ndarray, cp.ndarray]:
    """Convert (3, H, W) floats or packed 10-bit values to surfaces. Both planes share one buffer, which NVENC needs."""
    height, width = image.shape[-2:]
    dtype = cp.uint16 if spec.bit_depth == 10 else cp.uint8
    step_x, step_y = _CHROMA_STEPS[chroma_type]
    surface = cp.empty((height + 2 * height // (step_x * step_y), width), dtype)
    luma, chroma = surface[:height], surface[height:].reshape(height // step_y, width // step_x, 2)
    for rows in _bands(height) if image.dtype == cp.uint32 else [slice(0, height)]:
        rgb = to_floats(image[..., rows, :])
        luma_rows = luma[rows]
        chroma_rows = chroma[rows.start // step_y : rows.stop // step_y]
        _RGB_TO_LUMA(*rgb, _shift(spec), spec.luma_offset, spec.luma_scale, *spec.weights, dtype(0), luma_rows)
        _RGB_TO_CHROMA(
            *(rgb, width, rgb.shape[1], step_x, step_y, _shift(spec), spec.max_code),
            *(spec.chroma_offset, spec.chroma_scale, *spec.weights, dtype(0), chroma_rows),
        )
    return luma, chroma


def pack_rgb10(rgb: cp.ndarray) -> cp.ndarray:
    return _PACK_RGB10(*rgb)


def unpack_rgb10(packed: cp.ndarray) -> cp.ndarray:
    rgb = cp.empty((3, *packed.shape), cp.float32)
    _UNPACK_RGB10(packed, *rgb)
    return rgb


def to_packed(image: cp.ndarray) -> cp.ndarray:
    """Return an image as packed 10-bit values. It can be packed already."""
    return image if image.dtype == cp.uint32 else pack_rgb10(image)


def to_floats(image: cp.ndarray) -> cp.ndarray:
    """Return an image as (3, H, W) floats. It can have this form already."""
    return unpack_rgb10(image) if image.dtype == cp.uint32 else image


def frame_to_surfaces(frame: av.VideoFrame, spec: ColorSpec, chroma_type: str = "420") -> tuple[cp.ndarray, cp.ndarray]:
    if frame.format.name == "cuda":
        luma, chroma = (cp.from_dlpack(_PlaneAdapter(plane)) for plane in frame.planes)
        return luma, chroma
    dtype = np.uint16 if spec.bit_depth == 10 else np.uint8
    if chroma_type == "420":
        name = "p010le" if spec.bit_depth == 10 else "nv12"
    else:
        name = f"yuv{chroma_type}p" + ("10le" if spec.bit_depth == 10 else "")
    converted = frame.reformat(format=name, src_color_range=spec.color_range, dst_color_range=spec.color_range)
    planes = [np.frombuffer(p, dtype).reshape(p.height, -1) for p in converted.planes]
    if chroma_type != "420":
        # These formats have separate U and V planes, with 10-bit values in the lower bits.
        luma, u, v = (
            cp.asarray(data[:, : p.width]) << _shift(spec) for data, p in zip(planes, converted.planes, strict=True)
        )
        return luma, cp.stack((u, v), axis=-1)
    luma = cp.asarray(planes[0][:, : frame.width])
    chroma_width = (frame.width + 1) // 2
    return luma, cp.asarray(planes[1][:, : chroma_width * 2]).reshape(-1, chroma_width, 2)


def rgb_frame_to_rgb(frame: av.VideoFrame, bit_depth: int) -> cp.ndarray:
    """Copy an RGB frame from system memory to (3, H, W) floats from 0 to 1."""
    name, dtype = ("gbrp10le", np.uint16) if bit_depth == 10 else ("gbrp", np.uint8)
    # The planes have the order green, blue, red.
    green, blue, red = (
        cp.asarray(np.frombuffer(p, dtype).reshape(p.height, -1)[:, : p.width])
        for p in frame.reformat(format=name).planes
    )
    return cp.stack((red, green, blue)).astype(cp.float32) / (2**bit_depth - 1)


def surfaces_to_host_frame(luma: cp.ndarray, chroma: cp.ndarray, spec: ColorSpec, name: str) -> av.VideoFrame:
    """Copy the surfaces to system memory, with separate Y, U and V planes in the pixel format `name`."""
    # The "msb" formats also keep the value in the upper bits.
    shift = 0 if "msb" in name else _shift(spec)
    planes = [cp.asnumpy(plane >> shift) for plane in (luma, chroma[..., 0], chroma[..., 1])]
    return av.VideoFrame.from_dlpack(planes, format=name)


def surfaces_to_frame(luma: cp.ndarray, chroma: cp.ndarray, spec: ColorSpec, context: CudaContext) -> av.VideoFrame:
    # NVENC reads the surfaces outside this CUDA stream, so the kernels must be finished.
    cp.cuda.get_current_stream().synchronize()
    name = "p010le" if spec.bit_depth == 10 else "nv12"
    return av.VideoFrame.from_dlpack((luma, chroma), format=name, cuda_context=context)

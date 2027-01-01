# ABOUTME: Feasibility benchmark: runs VSR, frame generation and TrueHDR on one clip, all in GPU memory.
# ABOUTME: Prints speed, time per stage and peak VRAM as JSON. It is a measurement tool, not the converter.
import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import Any

import av
import cupy as cp
import nvvfx
from av.codec.hwaccel import HWAccel
from av.video.frame import CudaContext

# The nvidia-vfx type stubs omit attributes that exist at run time.
VideoSuperRes: Any = nvvfx.VideoSuperRes
VideoFrameGeneration: Any = nvvfx.VideoFrameGeneration
TrueHDR: Any = nvvfx.TrueHDR

NV12_TO_RGB = cp.ElementwiseKernel(
    "raw uint8 luma, raw uint8 chroma, int32 width",
    "float32 red, float32 green, float32 blue",
    """
    int row = i / width, col = i % width;
    float y = (luma[i] - 16.0f) / 219.0f;
    int c = (row / 2) * width + (col / 2) * 2;
    float u = (chroma[c] - 128.0f) / 224.0f, v = (chroma[c + 1] - 128.0f) / 224.0f;
    red = fminf(fmaxf(y + 1.5748f * v, 0.0f), 1.0f);
    green = fminf(fmaxf(y - 0.1873f * u - 0.4681f * v, 0.0f), 1.0f);
    blue = fminf(fmaxf(y + 1.8556f * u, 0.0f), 1.0f);
    """,
    "nv12_to_rgb",
)
RGB_TO_NV12 = cp.ElementwiseKernel(
    "raw float32 rgb, int32 width, int32 height",
    "uint8 out",
    """
    int size = width * height, row = i / width, col = i % width;
    if (row < height) {
        float y = 0.2126f * rgb[i] + 0.7152f * rgb[i + size] + 0.0722f * rgb[i + 2 * size];
        out = (unsigned char)(16.5f + 219.0f * y);
    } else {
        int p = (row - height) * 2 * width + (col / 2) * 2;
        float r = 0, g = 0, b = 0;
        for (int k = 0; k < 4; k++) {
            int q = p + (k & 1) + (k >> 1) * width;
            r += rgb[q] / 4; g += rgb[q + size] / 4; b += rgb[q + 2 * size] / 4;
        }
        float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        out = (unsigned char)(128.5f + 224.0f * ((col & 1) ? (r - y) / 1.5748f : (b - y) / 1.8556f));
    }
    """,
    "rgb_to_nv12",
)
HDR_TO_P010 = cp.ElementwiseKernel(
    "raw uint32 packed, int32 width, int32 height",
    "uint16 out",
    """
    int row = i / width, col = i % width;
    int count = row < height ? 1 : 4;
    int p = row < height ? (int)i : (row - height) * 2 * width + (col / 2) * 2;
    float r = 0, g = 0, b = 0;
    for (int k = 0; k < count; k++) {
        unsigned int w = packed[p + (k & 1) + (k >> 1) * width];
        r += (w & 1023) / 1023.0f / count;
        g += ((w >> 10) & 1023) / 1023.0f / count;
        b += ((w >> 20) & 1023) / 1023.0f / count;
    }
    float y = 0.2627f * r + 0.6780f * g + 0.0593f * b;
    float code = row < height ? 64.0f + 876.0f * y
        : 512.0f + 896.0f * ((col & 1) ? (r - y) / 1.4746f : (b - y) / 1.8814f);
    out = (unsigned short)((unsigned int)(code + 0.5f) << 6);
    """,
    "hdr_to_p010",
)


class PlaneAdapter:
    """Let CuPy import a PyAV plane: PyAV accepts only stream=None and no newer DLPack arguments."""

    def __init__(self, plane: Any) -> None:
        self.plane = plane

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.plane.__dlpack_device__()

    def __dlpack__(self, **_: Any) -> Any:
        return self.plane.__dlpack__(stream=None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--vsr", choices=list(VideoSuperRes.QualityLevel.__members__))
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--vfg", choices=list(VideoFrameGeneration.Mode.__members__))
    parser.add_argument("--vfg-first", action="store_true", help="interpolate before VSR")
    parser.add_argument("--hdr", action="store_true")
    parser.add_argument("--profile", action="store_true", help="wait for the GPU after each stage")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cp.zeros(1)  # Creates the CUDA context that FFmpeg then shares.
    stream = cp.cuda.Stream()
    stream.use()
    device = cp.cuda.Device()
    idle_free = device.mem_info[0]
    lowest_free = idle_free
    times: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)

    def timed(name: str, function: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        result = function()
        if args.profile:
            stream.synchronize()
        times[name] += time.perf_counter() - start
        calls[name] += 1
        return result

    hwaccel = HWAccel(
        device_type="cuda",
        allow_software_fallback=False,
        is_hw_owned=True,
        options={"primary_ctx": "0", "current_ctx": "1"},
    )
    source: Any = av.open(args.input, hwaccel=hwaccel)
    video = source.streams.video[0]
    in_width, in_height = video.width, video.height
    scale = args.scale if args.vsr else 1
    width, height = in_width * scale, in_height * scale

    vsr = vfg = hdr = None
    if args.vsr:
        vsr = VideoSuperRes(device=0, quality=VideoSuperRes.QualityLevel[args.vsr])
        vsr.input_width, vsr.input_height = in_width, in_height
        vsr.output_width, vsr.output_height = width, height
        vsr.load(stream_ptr=stream.ptr)
    if args.vfg:
        vfg = VideoFrameGeneration(
            mode=VideoFrameGeneration.Mode[args.vfg], automatic_shot_change_detection_enabled=True, device=0
        )
        vfg.input_width, vfg.input_height = (in_width, in_height) if args.vfg_first else (width, height)
        vfg.frame_multiplier = 2
        vfg.load(stream_ptr=stream.ptr)
    if args.hdr:
        hdr = TrueHDR(device=0)
        hdr.load(stream_ptr=stream.ptr)

    def run_effect(name: str, effect: Any, *inputs: Any, **options: Any) -> cp.ndarray:
        return timed(
            name,
            lambda: cp.from_dlpack(effect.run(*inputs, stream_ptr=stream.ptr, non_blocking=True, **options)).copy(),
        )

    def to_rgb(frame: av.VideoFrame) -> cp.ndarray:
        luma, chroma = (cp.ascontiguousarray(cp.from_dlpack(PlaneAdapter(p))) for p in frame.planes)
        rgb = cp.empty((3, in_height, in_width), cp.float32)
        NV12_TO_RGB(luma, chroma, in_width, rgb[0], rgb[1], rgb[2])
        return rgb

    def upscale(frames: Iterator[cp.ndarray]) -> Iterator[cp.ndarray]:
        for rgb in frames:
            yield run_effect("vsr", vsr, rgb) if vsr else rgb

    def interpolate(frames: Iterator[cp.ndarray]) -> Iterator[cp.ndarray]:
        previous = None
        for rgb in frames:
            if vfg and previous is not None:
                yield run_effect("vfg", vfg, previous, rgb, frame_index=1)
            yield rgb
            previous = rgb

    def decode() -> Iterator[cp.ndarray]:
        for index, frame in enumerate(source.decode(video)):
            if index == args.frames:
                return
            yield timed("decode+rgb", lambda frame=frame: to_rgb(frame))

    context = CudaContext(device_id=0, primary_ctx=False, current_ctx=True)
    target: Any = av.open(args.output, "w")
    out = target.add_stream("hevc_nvenc", rate=video.average_rate * (2 if vfg else 1))
    out.width, out.height, out.pix_fmt = width, height, "cuda"
    out.options = {"preset": "p5", "rc": "vbr", "cq": "19", "b": "0"}
    if hdr:
        codec = out.codec_context
        codec.color_range, codec.colorspace, codec.color_trc, codec.color_primaries = 1, 9, 16, 9

    def encode(rgb: cp.ndarray, pts: int) -> None:
        dtype, kernel, name = (cp.uint16, HDR_TO_P010, "p010le") if hdr else (cp.uint8, RGB_TO_NV12, "nv12")
        surface = cp.empty((height * 3 // 2, width), dtype)
        kernel(rgb, width, height, surface)
        stream.synchronize()  # NVENC reads the surface outside this CUDA stream.
        planes = (surface[:height], surface[height:].reshape(height // 2, width // 2, 2))
        frame = av.VideoFrame.from_dlpack(planes, format=name, cuda_context=context)
        frame.pts = pts
        target.mux(out.encode(frame))

    frames = decode()
    frames = upscale(interpolate(frames)) if args.vfg_first else interpolate(upscale(frames))
    written = 0
    start = time.perf_counter()
    for rgb in frames:
        final = run_effect("hdr", hdr, rgb) if hdr else rgb
        timed("yuv+encode", lambda final=final, pts=written: encode(final, pts))
        written += 1
        lowest_free = min(lowest_free, device.mem_info[0])
    target.mux(out.encode(None))
    target.close()
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "in": f"{in_width}x{in_height}",
                "out": f"{width}x{height}",
                "written": written,
                "source_fps": round(calls["decode+rgb"] / elapsed, 1),
                "output_fps": round(written / elapsed, 1),
                "peak_vram_mb": (idle_free - lowest_free) // 2**20,
                "ms_per_call": {k: round(v / calls[k] * 1000, 2) for k, v in times.items()},
            }
        )
    )
    for effect in (vsr, vfg, hdr):
        if effect:
            effect.close()


if __name__ == "__main__":
    main()

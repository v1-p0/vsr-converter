# pyright: basic
# ABOUTME: Measures what the GPU can do at the limits: 8K frame generation, HDR pictures in VSR, encoder formats.
# ABOUTME: Prints one JSON line per measurement. It is a measurement tool, not the converter.
import argparse
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cupy as cp
import numpy as np

from vsr_converter.color import HDR10
from vsr_converter.frame_generator import FrameGenerator
from vsr_converter.settings import Settings
from vsr_converter.surfaces import frame_to_surfaces, to_floats, yuv_to_rgb
from vsr_converter.upscaler import Upscaler

MEGABYTE = 2**20


def report(**values: Any) -> None:
    print(json.dumps(values), flush=True)


def used() -> int:
    free, total = cp.cuda.Device().mem_info
    return (total - free) // MEGABYTE


def frame_generation(width: int, height: int, bit_depth: int, quality: str) -> None:
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before, stage = used(), "load"
    result: dict[str, Any] = {"test": "fps", "size": f"{width}x{height}", "bits": bit_depth, "quality": quality}
    try:
        with FrameGenerator(width, height, bit_depth == 10, quality) as generator:
            result["load_mb"] = used() - before
            stage = "frames"
            first = cp.random.random((3, height, width), dtype=cp.float32)
            second = cp.roll(first, 8, axis=2)
            stage = "run"
            generator.run(first, second, Fraction(1, 2))
            cp.cuda.get_current_stream().synchronize()
            result["run_mb"], result["pool_mb"] = used() - before, pool.total_bytes() // MEGABYTE
            start = time.perf_counter()
            for _ in range(3):
                generator.run(first, second, Fraction(1, 2))
            cp.cuda.get_current_stream().synchronize()
            result["ms"] = round((time.perf_counter() - start) / 3 * 1000)
        report(**result, ok=True)
    except Exception as error:
        report(**result, ok=False, stage=stage, error=str(error)[:200])


def psnr(a: Any, b: Any) -> float:
    return round(float(-10 * cp.log10(cp.mean((a - b) ** 2))), 2)


def pq_to_hlg(rgb: Any) -> Any:
    """Convert PQ codes to HLG codes for a 1000 nit display, without the small colour correction of BT.2100."""
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
    power = rgb ** (1 / m2)
    light = cp.minimum((cp.maximum(power - c1, 0) / (c2 - c3 * power)) ** (1 / m1) * 10, 1)
    scene = light ** (1 / 1.2)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    return cp.where(scene <= 1 / 12, cp.sqrt(3 * scene), a * cp.log(cp.maximum(12 * scene - b, 1e-6)) + c)


def hdr_picture(path: Path, folder: Path) -> None:
    """Shrink an HDR picture, enlarge it again, and compare the result with the original."""
    with av.open(path) as container:
        frames = [f for _, f in zip(range(40), container.decode(video=0), strict=False)]
    pq = yuv_to_rgb(*frame_to_surfaces(frames[-1], HDR10), HDR10)
    for name, original in {"pq": pq, "hlg": pq_to_hlg(pq)}.items():
        _, height, width = original.shape
        small = original.reshape(3, height // 2, 2, width // 2, 2).mean(axis=(2, 4))
        for quality in ("bicubic", "high", "ultra", "highbitrate-ultra"):
            with Upscaler(width // 2, height // 2, True, Settings(quality=quality)) as upscaler:
                result = to_floats(upscaler.run(small))
                shift = [round(float(v) * 1023, 2) for v in (result - original).mean(axis=(1, 2))]
                report(test="hdr", curve=name, quality=quality, psnr=psnr(result, original), mean_shift_10bit=shift)
                crop = cp.asnumpy(result[:, :720, :1280].transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)
            av.VideoFrame.from_ndarray(crop, format="rgb24").save(str(folder / f"{name}-{quality}.png"))
        crop = cp.asnumpy(original[:, :720, :1280].transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)
        av.VideoFrame.from_ndarray(crop, format="rgb24").save(str(folder / f"{name}-original.png"))


def encoder(name: str, pixel_format: str, width: int, height: int, options: dict[str, str]) -> None:
    result = {"test": "encode", "encoder": name, "format": pixel_format, "size": f"{width}x{height}"}
    frames = 8
    try:
        with av.open("/dev/null", "w", format="matroska") as target:
            stream: Any = target.add_stream(name, rate=24)
            stream.width, stream.height, stream.pix_fmt, stream.options = width, height, pixel_format, options
            planes = cp.random.randint(16, 235, (3, height // 8, width // 8), dtype=cp.uint8)
            planes = planes.repeat(8, axis=1).repeat(8, axis=2)
            start = time.perf_counter()
            for pts in range(frames):
                host = [np.ascontiguousarray(plane) for plane in cp.asnumpy(cp.roll(planes, pts, axis=2))]
                frame = av.VideoFrame.from_dlpack(host, format="yuv444p")
                frame.pts = pts
                target.mux(stream.encode(frame))
            target.mux(stream.encode(None))
        report(**result, ok=True, fps=round(frames / (time.perf_counter() - start), 1))
    except Exception as error:
        report(**result, ok=False, error=str(error)[:120])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdr", type=Path, help="HDR10 video; pictures are written to --output")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--fps", action="store_true")
    parser.add_argument("--encoders", action="store_true")
    args = parser.parse_args()
    if args.fps:
        for size in ((3840, 2160), (5120, 2880), (7680, 4320)):
            for quality in ("medium", "high"):
                frame_generation(*size, 10, quality)
        frame_generation(7680, 4320, 8, "medium")
    if args.hdr:
        hdr_picture(args.hdr, args.output)
    if args.encoders:
        nvenc = {"preset": "p5", "rc": "vbr", "cq": "19", "b": "0"}
        for codec in ("h264", "hevc", "av1"):
            for pixel_format in ("yuv420p", "p010le", "nv16", "p210le", "yuv444p", "yuv444p10msble"):
                encoder(f"{codec}_nvenc", pixel_format, 1920, 1080, nvenc)
            for width in (4096, 4098, 8192, 8194):
                encoder(f"{codec}_nvenc", "yuv420p", width, 2160, nvenc)
        encoder("libx264", "yuv444p10le", 3840, 2160, {"preset": "medium", "crf": "19"})
        encoder(
            "libx265", "yuv444p10le", 3840, 2160, {"preset": "medium", "crf": "19", "x265-params": "log-level=error"}
        )
        encoder("libsvtav1", "yuv420p10le", 3840, 2160, {"preset": "8", "crf": "24"})


if __name__ == "__main__":
    main()

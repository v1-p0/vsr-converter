# ABOUTME: Converts one file: decode, apply the NVIDIA effects, encode, copy the other streams.
# ABOUTME: FFmpeg and CuPy share one CUDA context, so frames stay in GPU memory.
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import av
import cupy as cp
import nvvfx
from av.codec.hwaccel import HWAccel
from av.container import InputContainer, OutputContainer
from av.error import FFmpegError
from av.packet import Packet
from av.video.frame import CudaContext, VideoFrame

from vsr_converter.color import HDR10, ColorSpec, check_hdr_source
from vsr_converter.deinterlacer import Deinterlacer
from vsr_converter.encoder import Encoder, choose_encoder
from vsr_converter.errors import ConversionError
from vsr_converter.frame_generator import FrameGenerator
from vsr_converter.hdr10 import truehdr_metadata
from vsr_converter.memory import NORMAL_PLAN, Plan, choose_plan, find_problem, is_memory_short
from vsr_converter.output import partial_output
from vsr_converter.settings import NO_VSR, Settings
from vsr_converter.source import RGB, Source, display_time, probe_source
from vsr_converter.streams import StreamCopier, main_video_stream
from vsr_converter.surfaces import (
    frame_to_surfaces,
    rgb_frame_to_rgb,
    rgb_to_yuv,
    surfaces_to_frame,
    surfaces_to_host_frame,
    to_packed,
    yuv_to_packed,
    yuv_to_rgb,
)
from vsr_converter.timing import KEEP_SOURCE, make_timing
from vsr_converter.truehdr import HdrConverter
from vsr_converter.upscaler import Upscaler

Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class Result:
    frames: int
    written: int
    seconds: float
    width: int
    height: int
    warnings: list[str]


def convert(
    source: Path,
    target: Path,
    settings: Settings,
    *,
    overwrite: bool = False,
    progress: Progress | None = None,
    plan: Plan | None = None,
) -> Result:
    """Convert one file. Without a plan, the free GPU memory decides how frames are generated."""
    with partial_output(source, target, overwrite=overwrite) as partial:
        start_cuda()
        try:
            info = probe_source(source)
            warning = None
            if plan is None:
                plan, warning = _plan_for(source, info, settings)
            with _open_input(source, info, settings) as reader, av.open(partial, "w") as writer:
                result = _Conversion(reader, writer, info, settings, plan).run(progress)
            return replace(result, warnings=[*result.warnings, warning]) if warning else result
        except FFmpegError as error:
            raise ConversionError(f"FFmpeg failed: {error}") from error
        except (nvvfx.NvVFXError, cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as error:
            raise ConversionError(f"the GPU cannot process this video with these settings: {error}") from error
        finally:
            # The next file can have another size, which cannot reuse these blocks.
            cp.get_default_memory_pool().free_all_blocks()


def start_cuda() -> None:
    """Create the CUDA context, or explain that there is no usable GPU."""
    try:
        # CuPy creates the CUDA context here. FFmpeg then uses the same one.
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError as error:
        raise ConversionError(f"no usable NVIDIA GPU: {error}") from error


def convert_beginning(source: Path, settings: Settings, plan: Plan, frames: int, *, reserve: int) -> None:
    """Convert only some frames and write no file, to find out if the GPU memory is sufficient.

    `reserve` is the number of bytes that must stay free.
    """
    start_cuda()
    unused = cp.empty(reserve, cp.uint8)
    info = probe_source(source)
    with _open_input(source, info, settings) as reader, av.open("/dev/null", "w", format="matroska") as writer:
        _Conversion(reader, writer, info, settings, plan).run(None, limit=frames)
    del unused


def _plan_for(source: Path, info: Source, settings: Settings) -> tuple[Plan, str | None]:
    width, height = info.width * settings.scale, info.height * settings.scale
    if settings.fps == KEEP_SOURCE or not is_memory_short(cp.cuda.Device().mem_info[0], width, height):
        return NORMAL_PLAN, None
    return choose_plan(settings, f"{width}x{height}", try_plan=partial(find_problem, source, settings))


def _open_input(path: Path, source: Source, settings: Settings) -> InputContainer:
    # The deinterlacer runs on the CPU.
    if not source.on_gpu or (source.interlaced and settings.deinterlace != "off"):
        return av.open(path)
    options: dict[str, object] = {"primary_ctx": "0", "current_ctx": "1"}
    return av.open(path, hwaccel=HWAccel("cuda", options=options, is_hw_owned=True))


class _Conversion:
    def __init__(
        self, reader: InputContainer, writer: OutputContainer, source: Source, settings: Settings, plan: Plan
    ) -> None:
        self._plan = plan
        self._reader, self._writer, self._source, self._settings = reader, writer, source, settings
        self._use_truehdr = settings.hdr and not source.spec.is_hdr
        self._output_spec = _output_color(source.spec, settings)
        # More chroma than the output stores is not necessary.
        self._source_chroma = "420" if settings.chroma == "420" else source.chroma
        self._video = main_video_stream(reader)
        self._width, self._height = self._video.width * settings.scale, self._video.height * settings.scale
        if self._width % 2 or self._height % 2:
            raise ConversionError(f"output size {self._width}x{self._height} is odd: use --scale 2 or 4")
        self._choice = choose_encoder(settings, self._output_spec.bit_depth, self._width, self._height)
        source_rate = self._video.guessed_rate or self._video.average_rate or Fraction(25)
        self._source_rate = Fraction(source_rate.numerator, source_rate.denominator)
        tick = self._video.time_base
        self._tick = Fraction(tick.numerator, tick.denominator)
        self._deinterlacer: Deinterlacer | None = None
        if source.interlaced and settings.deinterlace != "off":
            self._deinterlacer = Deinterlacer(settings.deinterlace, self._tick)
            # A field can be halfway between two frames.
            self._tick /= 2
            if settings.deinterlace == "double":
                self._source_rate *= 2
        self._timing = make_timing(settings.fps, self._source_rate, self._tick)
        self._encoder = self._make_encoder()
        self._copier = StreamCopier(reader, writer, skip=self._video)
        self._context = CudaContext(device_id=0, primary_ctx=False, current_ctx=True)
        self._frames = 0
        self._written = 0
        self._previous: tuple[Any, int] | None = None
        self._last_duration = 0
        self._waiting: list[Packet[Any]] = []
        self._last_pts: int | None = None

    def _make_encoder(self) -> Encoder:
        rate = self._timing.rate(self._source_rate) if self._timing else self._source_rate
        # The source time base keeps the exact frame times of variable frame rate video.
        time_base = self._timing.time_base if self._timing else self._tick
        return Encoder(
            *(self._writer, self._video, self._choice, self._output_spec, self._settings),
            rate=rate,
            time_base=time_base,
            hdr=truehdr_metadata(self._settings.hdr_peak) if self._use_truehdr else self._source.hdr,
        )

    def run(self, progress: Progress | None, *, limit: int | None = None) -> Result:
        start = time.monotonic()
        with ExitStack() as stack:
            self._start_effects(stack)
            for packet in self._reader.demux():
                if limit and self._frames >= limit:
                    break
                if packet.stream.index != self._video.index:
                    self._copy(packet)
                    continue
                for frame in packet.decode():
                    if isinstance(frame, VideoFrame):
                        self._take_frame(frame)
                        if progress:
                            progress(self._frames, self._video.frames)
            if self._deinterlacer:
                self._convert_pictures(self._deinterlacer.finish())
            self._finish_timing()
            self._encoder.encode(None)
        if self._frames == 0:
            raise ConversionError("the input has no decodable video frames")
        return Result(
            self._frames, self._written, time.monotonic() - start, self._width, self._height, self._warnings()
        )

    def _copy(self, packet: Packet[Any]) -> None:
        # The first copied packet writes the file header. That needs an open encoder, and an encoder opens
        # only with the first frame.
        if self._written == 0:
            self._waiting.append(packet)
        else:
            self._copier.copy(packet)

    def _start_effects(self, stack: ExitStack) -> None:
        video, settings, plan = self._video, self._settings, self._plan
        packed = plan.packed or self._output_spec.bit_depth == 10
        self._upscaler = self._generator = self._hdr = None
        if settings.quality != NO_VSR:
            self._upscaler = stack.enter_context(Upscaler(video.width, video.height, packed, settings))
        if self._timing:
            scale = 1 if plan.generate_first else settings.scale
            width, height = video.width * scale, video.height * scale
            quality = plan.fps_quality or settings.fps_quality
            self._generator = stack.enter_context(FrameGenerator(width, height, packed, quality))
        if self._use_truehdr:
            self._hdr = stack.enter_context(HdrConverter(settings))

    def _take_frame(self, frame: VideoFrame) -> None:
        if (frame.width, frame.height) != (self._video.width, self._video.height):
            raise ConversionError(f"the picture size changes to {frame.width}x{frame.height} inside the video")
        self._frames += 1
        pts = self._next_pts(frame)
        if self._deinterlacer:
            frame.pts = pts
            self._convert_pictures(self._deinterlacer.push(frame))
        else:
            self._convert_frame(frame, pts, frame.duration)

    def _convert_pictures(self, pictures: list[VideoFrame]) -> None:
        for picture in pictures:
            base: Any = picture.time_base
            seconds = Fraction(picture.pts or 0) * Fraction(base.numerator, base.denominator)
            self._convert_frame(picture, round(seconds / self._tick), 0)

    def _convert_frame(self, frame: VideoFrame, pts: int, duration: int) -> None:
        spec = self._source.spec
        if self._source.chroma == RGB:
            rgb = rgb_frame_to_rgb(frame, spec.bit_depth)
        else:
            to_image = yuv_to_packed if self._plan.packed else yuv_to_rgb
            rgb = to_image(*frame_to_surfaces(frame, spec, self._source_chroma), spec)
        if self._plan.packed:
            rgb = to_packed(rgb)
        # VSR normally comes first, so it processes only the real frames.
        if self._upscaler and not self._plan.generate_first:
            rgb = self._upscaler.run(rgb)
        if not self._timing:
            self._write(rgb, pts)
            return
        if self._previous:
            previous, previous_pts = self._previous
            for slot in self._timing.between(previous_pts, pts):
                image = (
                    self._generator.run(previous, rgb, slot.position) if self._generator and slot.position else previous
                )
                self._write(image, slot.pts)
        self._previous = rgb, pts
        self._last_duration = duration or round(1 / (self._source_rate * self._tick))

    def _finish_timing(self) -> None:
        if self._timing and self._previous:
            image, pts = self._previous
            for slot in self._timing.after(pts, self._last_duration):
                self._write(image, slot.pts)

    def _write(self, rgb: Any, pts: int) -> None:
        if self._upscaler and self._plan.generate_first:
            rgb = self._upscaler.run(rgb)
        # The other effects expect SDR, so TrueHDR comes last.
        if self._hdr:
            rgb = self._hdr.run(rgb)
        surfaces = rgb_to_yuv(rgb, self._output_spec, self._settings.chroma)
        if self._choice.frame_format is None:
            output = surfaces_to_frame(*surfaces, self._output_spec, self._context)
        else:
            output = surfaces_to_host_frame(*surfaces, self._output_spec, self._choice.frame_format)
        output.pts, output.time_base = pts, self._encoder.time_base
        self._encoder.encode(output)
        self._written += 1
        for packet in self._waiting:
            self._copier.copy(packet)
        self._waiting.clear()

    def _next_pts(self, frame: VideoFrame) -> int:
        """Return the frame time. Some old formats have none, so continue at the frame rate."""
        pts = display_time(frame, self._reader)
        if pts is None:
            step = round(1 / ((self._video.guessed_rate or 25) * self._video.time_base))
            pts = 0 if self._last_pts is None else self._last_pts + max(step, 1)
        self._last_pts = pts
        return pts

    def _warnings(self) -> list[str]:
        warnings = [*self._source.warnings, *self._copier.warnings]
        if self._choice.warning:
            warnings.append(self._choice.warning)
        if self._source.interlaced and not self._deinterlacer:
            warnings.append("the input is interlaced: --deinterlace double or single gives a better result")
        if self._settings.hdr and not self._use_truehdr:
            warnings.append("the source is already HDR, so TrueHDR is not used")
        if self._settings.fps != KEEP_SOURCE and not self._timing:
            rate = f"{float(self._source_rate):.5g}"
            warnings.append(f"the source already has {rate} fps, so no frames are generated")
        return warnings


def _output_color(source: ColorSpec, settings: Settings) -> ColorSpec:
    if source.is_hdr:
        # NVIDIA made the effects for SDR, but the HDR code values work as well: both have equal steps for the eye.
        if settings.codec == "h264":
            raise ConversionError("the source is HDR, and players do not support HDR in H.264: use --codec hevc or av1")
        return replace(source, bit_depth=10)
    if settings.hdr:
        check_hdr_source(source)
        return HDR10
    return replace(source, bit_depth=10) if settings.ten_bit else source

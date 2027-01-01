# ABOUTME: Chooses the encoder for the output (H.264, HEVC or AV1, on the GPU or the CPU) and runs it.
# ABOUTME: The installed GPU is asked what it can encode, so there is no list of GPU models here.
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from typing import Any

from av.codec.context import CodecContext
from av.container import OutputContainer
from av.error import FFmpegError
from av.error import MemoryError as FFmpegMemoryError
from av.video.frame import VideoFrame
from av.video.stream import VideoStream

from vsr_converter.color import ColorSpec
from vsr_converter.errors import ConversionError
from vsr_converter.hdr10 import HdrMetadata, add_to_key_frame
from vsr_converter.level import choose_level
from vsr_converter.settings import Settings
from vsr_converter.streams import copy_tags

# SVT-AV1 prints its settings to stderr unless only errors are requested.
os.environ.setdefault("SVT_LOG", "1")

# No GPU encodes larger pictures, and few devices can play them.
COMMON_MAX_SIZE = 8192
CPU_ENCODERS = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
# Preset p1 (fast) to p7 (best compression) in the words of each CPU encoder.
X26X_PRESETS = ("superfast", "veryfast", "faster", "fast", "medium", "slow", "slower")
# NVENC pixel formats for 8 and 10 bits.
NVENC_FORMATS = {
    "420": ("nv12", "p010le"),
    "422": ("nv16", "p210le"),
    "444": ("yuv444p", "yuv444p10msble"),
}
SVT_PRESETS = ("10", "9", "8", "7", "6", "5", "4")

GpuTest = Callable[[str, str, int, int], bool]


@dataclass(frozen=True)
class EncoderChoice:
    name: str
    pixel_format: str
    on_gpu: bool
    # Format of the frames in system memory. None means that they stay in GPU memory.
    frame_format: str | None = None
    warning: str | None = None


@lru_cache
def gpu_supports(name: str, pixel_format: str, width: int, height: int) -> bool:
    """Open the GPU encoder without a picture to find out if this GPU has the codec, format and size."""
    context: Any = CodecContext.create(name, "w")
    context.width, context.height, context.pix_fmt = width, height, pixel_format
    context.time_base = Fraction(1, 25)
    try:
        context.open()
    except FFmpegError:
        return False
    return True


def choose_encoder(
    settings: Settings, bit_depth: int, width: int, height: int, *, gpu_supports: GpuTest = gpu_supports
) -> EncoderChoice:
    chroma = settings.chroma
    planar = f"yuv{chroma}p" + ("10le" if bit_depth == 10 else "")
    cpu = EncoderChoice(CPU_ENCODERS[settings.codec], planar, on_gpu=False, frame_format=planar)
    if settings.encoder == "cpu":
        return cpu
    pixel_format = NVENC_FORMATS[chroma][1 if bit_depth == 10 else 0]
    # PyAV can pass only 4:2:0 to NVENC inside GPU memory. It packs the planes of 4:2:2 itself.
    frame_format = {"420": None, "422": planar, "444": pixel_format}[chroma]
    gpu = EncoderChoice(f"{settings.codec}_nvenc", pixel_format, on_gpu=True, frame_format=frame_format)
    if gpu_supports(gpu.name, gpu.pixel_format, width, height):
        return gpu
    problem = f"this GPU cannot encode {bit_depth}-bit {':'.join(chroma)} {settings.codec} at {width}x{height}"
    if settings.encoder == "gpu":
        raise ConversionError(f"{problem}: use --encoder cpu or auto")
    warning = f"{problem}, so the slower CPU encoder {cpu.name} is used"
    if max(width, height) > COMMON_MAX_SIZE:
        warning += ". Few devices can play a picture of this size"
    return replace(cpu, warning=warning)


def encoder_options(name: str, settings: Settings, width: int, height: int, rate: Fraction | int) -> dict[str, str]:
    # The quality scale of AV1 goes to 63 instead of 51.
    quality = str(round(settings.cq * 63 / 51)) if settings.codec == "av1" else str(settings.cq)
    step = int(settings.preset[1:]) - 1
    if name == "libsvtav1":
        return {"preset": SVT_PRESETS[step], "crf": quality}
    if name == "libx264":
        return {"preset": X26X_PRESETS[step], "crf": quality}
    if name == "libx265":
        return {"preset": X26X_PRESETS[step], "crf": quality, "x265-params": "log-level=error"}
    level, max_bit_rate = choose_level(settings.codec, width, height, rate)
    options = {"preset": settings.preset, "tune": "hq", "rc": "vbr", "cq": quality, "b": "0"}
    options |= {"maxrate": str(max_bit_rate), "bufsize": str(max_bit_rate)}
    # H.264 has no tiers. With an explicit AV1 level, NVENC accepts only low bitrate limits, for example
    # 16 Mbit/s for 1080p at 24 fps. Without one it writes level 31, which means "no limit".
    if settings.codec != "av1":
        options["level"] = level
    if settings.codec != "h264":
        options["tier"] = "1"
    return options


class Encoder:
    """Encodes the pictures and writes them into the output file."""

    def __init__(
        self,
        writer: OutputContainer,
        source: VideoStream,
        choice: EncoderChoice,
        spec: ColorSpec,
        settings: Settings,
        *,
        rate: Fraction,
        time_base: Fraction,
        hdr: HdrMetadata | None,
    ) -> None:
        self._writer, self._name, self._codec = writer, choice.name, settings.codec
        self._hdr = hdr
        width, height = source.width * settings.scale, source.height * settings.scale
        self._size = f"{width}x{height}"
        stream: Any = writer.add_stream(choice.name, rate=rate)
        self._stream: VideoStream = stream
        stream.width, stream.height = width, height
        stream.pix_fmt = "cuda" if choice.frame_format is None else choice.pixel_format
        stream.options = encoder_options(choice.name, settings, width, height, rate)
        context: Any = stream.codec_context
        context.time_base = time_base
        context.sample_aspect_ratio = source.sample_aspect_ratio or 1
        context.colorspace, context.color_range = spec.matrix, spec.color_range
        context.color_primaries, context.color_trc = spec.primaries, spec.transfer
        if settings.codec == "hevc" and ("mp4" in writer.format.name or "mov" in writer.format.name):
            context.codec_tag = "hvc1"  # Apple players do not accept the default tag.
        matrix = source.codec_context.coded_side_data.get("display_matrix")
        if matrix:
            stream.set_display_matrix(struct.unpack("=9i", matrix))
        copy_tags(source, stream)

    @property
    def time_base(self) -> Any:
        return self._stream.codec_context.time_base

    def encode(self, frame: VideoFrame | None) -> None:
        """Encode one picture. None writes the pictures that the encoder still holds."""
        try:
            packets = self._stream.encode(frame)
        except FFmpegMemoryError as error:
            raise ConversionError(f"{self._name} has not enough memory for {self._size} pictures") from error
        for packet in packets:
            if self._hdr:
                packet = add_to_key_frame(packet, self._codec, self._hdr)
            self._writer.mux(packet)

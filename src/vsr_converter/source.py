# ABOUTME: Checks the source video: colour, chroma type, frame times and what the output loses.
# ABOUTME: Reads the file without the GPU decoder, because with it FFmpeg reports only "cuda" as the format.
from dataclasses import dataclass
from pathlib import Path

import av
from av.container import InputContainer
from av.video.format import VideoFormat
from av.video.frame import VideoFrame
from av.video.stream import VideoStream

from vsr_converter.color import LIMITED, MATRIX_BT709, MATRIX_BT2020_NCL, PRIMARIES_BT2020, ColorSpec, resolve_color
from vsr_converter.errors import ConversionError
from vsr_converter.hdr10 import NO_METADATA, HdrMetadata, read_metadata
from vsr_converter.streams import main_video_stream

# Pixel formats that the GPU can decode. FFmpeg decodes the others on the CPU.
GPU_PIXEL_FORMATS = {"yuv420p", "yuvj420p", "nv12", "yuv420p10le", "p010le"}
# Used in place of a chroma type for video that has no luma and chroma.
RGB = "rgb"
INTERLACED_FIELD_ORDERS = {2, 3, 4, 5}


@dataclass(frozen=True)
class Source:
    width: int
    height: int
    # For RGB video this is the YUV format of the output.
    spec: ColorSpec
    chroma: str
    on_gpu: bool
    warnings: tuple[str, ...] = ()
    hdr: HdrMetadata = NO_METADATA
    interlaced: bool = False


def probe_source(path: Path) -> Source:
    with av.open(path) as container:
        video = main_video_stream(container)
        warnings: list[str] = []
        if any(component.is_alpha for component in video.format.components):
            warnings.append("the transparency of the video is not kept")
        stream_data = video.codec_context.coded_side_data
        check_dolby_vision(stream_data.get("dovi_conf"))
        spec, chroma, on_gpu = _color_of(video), _chroma_of(video.format), video.pix_fmt in GPU_PIXEL_FORMATS
        hdr = NO_METADATA
        if spec.is_hdr:
            # Some files have this data only in the container, others only in the video stream.
            frame_data = _first_frame_data(container, video)
            hdr = read_metadata(
                frame_data.get("MASTERING_DISPLAY_METADATA") or stream_data.get("mastering_display_metadata"),
                frame_data.get("CONTENT_LIGHT_LEVEL") or stream_data.get("content_light_level"),
            )
            if "dovi_conf" in stream_data or "DOVI_RPU_BUFFER" in frame_data:
                warnings.append("the Dolby Vision data is not kept, only the normal HDR picture")
            if "DYNAMIC_HDR_PLUS" in frame_data:
                warnings.append("the HDR10+ data is not kept, only the normal HDR10 picture")
        interlaced = video.codec_context.field_order in INTERLACED_FIELD_ORDERS
        return Source(video.width, video.height, spec, chroma, on_gpu, tuple(warnings), hdr=hdr, interlaced=interlaced)


def display_time(frame: VideoFrame, container: InputContainer) -> int | None:
    """Return the time at which to show the frame, or None if the file does not give one."""
    # AVI stores no display times. FFmpeg guesses them, and the guess is wrong if B-frames change the order.
    return frame.dts if container.format.name == "avi" else frame.pts


def check_dolby_vision(configuration: bytes | None) -> None:
    """Reject Dolby Vision video whose picture has special colours, because it looks green and purple."""
    # Byte 2 is the profile. Byte 7 tells which normal format the picture agrees with; 0 means none.
    if configuration and len(configuration) > 7 and (configuration[2] == 5 or configuration[7] == 0):
        raise ConversionError(f"Dolby Vision profile {configuration[2]} has no normal HDR picture: it is not supported")


def _first_frame_data(container: InputContainer, video: VideoStream) -> dict[str, bytes]:
    for frame in container.decode(video):
        return {data.type.name: bytes(data) for data in frame.side_data.values()}
    return {}


def _is_rgb(pixel_format: VideoFormat) -> bool:
    # A palette holds RGB colours.
    return pixel_format.is_rgb or pixel_format.has_palette


def _chroma_of(pixel_format: VideoFormat) -> str:
    """Return the smallest chroma type that keeps the colour detail of the source."""
    if _is_rgb(pixel_format):
        return RGB
    full_width = pixel_format.chroma_width(16) == 16
    full_height = pixel_format.chroma_height(16) == 16
    return "444" if full_width else "422" if full_height else "420"


def _color_of(video: VideoStream) -> ColorSpec:
    codec, pixel_format = video.codec_context, video.format
    matrix, color_range = codec.colorspace, codec.color_range
    if _is_rgb(pixel_format):
        matrix = MATRIX_BT2020_NCL if codec.color_primaries == PRIMARIES_BT2020 else MATRIX_BT709
        color_range = LIMITED
    elif pixel_format.name.startswith("yuvj"):
        color_range = 2
    return resolve_color(
        matrix=matrix,
        color_range=color_range,
        primaries=codec.color_primaries,
        transfer=codec.color_trc,
        height=video.height,
        bit_depth=10 if pixel_format.components[0].bits > 8 else 8,
    )

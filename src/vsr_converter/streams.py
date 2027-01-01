# ABOUTME: Copies everything except the main video: audio, subtitles, attachments, chapters and tags.
# ABOUTME: Packets are copied without re-encoding.
from pathlib import PurePath
from typing import Any

import av
from av.container import InputContainer, OutputContainer
from av.packet import Packet
from av.stream import AttachmentStream, Disposition, Stream
from av.video.stream import VideoStream

from vsr_converter.errors import ConversionError

# The muxer writes these itself. The source values describe the source file.
GENERATED_TAGS = {"ENCODER", "DURATION", "BPS", "NUMBER_OF_FRAMES", "NUMBER_OF_BYTES"}


def main_video_stream(source: InputContainer) -> VideoStream:
    for stream in source.streams.video:
        if not stream.disposition & Disposition.attached_pic:
            return stream
    raise ConversionError("the input has no video stream")


def copy_tags(source: Stream, target: Stream) -> None:
    tags = {k: v for k, v in source.metadata.items() if k.upper().split("-")[0] not in GENERATED_TAGS}
    target.metadata.update(tags)
    target.disposition = source.disposition


def _attached_picture(source: InputContainer, index: int) -> bytes:
    # A second reader is used because reading here would move the position of the source.
    with av.open(source.name) as container:
        for packet in container.demux(container.streams[index]):
            if packet.size:
                return bytes(packet)
    raise ConversionError(f"cannot read the cover picture in stream {index}")


class StreamCopier:
    """Adds a copy of each stream except `skip` to the target, then copies packets into it."""

    def __init__(self, source: InputContainer, target: OutputContainer, *, skip: Stream) -> None:
        self.warnings: list[str] = []
        self._source, self._target = source, target
        self._copies: dict[int, Stream] = {}
        target.metadata.update({k: v for k, v in source.metadata.items() if k.upper() != "ENCODER"})
        target.set_chapters(source.chapters())
        for stream in source.streams:
            if stream.index != skip.index:
                self._add(stream)

    def _add(self, stream: Any) -> None:
        if isinstance(stream, AttachmentStream):
            name = stream.metadata.get("filename", f"attachment-{stream.index}")
            self._target.add_attachment(name, stream.mimetype or "application/octet-stream", stream.data)
            return
        if stream.disposition & Disposition.attached_pic and "matroska" in self._target.format.name:
            self._attach_cover(stream)
            return
        if stream.type not in ("audio", "subtitle", "video"):
            self.warnings.append(f"stream {stream.index} ({stream.type}) is not copied")
            return
        try:
            copy = self._target.add_stream_from_template(stream)
        except ValueError as error:
            raise ConversionError(
                f"cannot copy {stream.type} stream {stream.index}: {error}. Use an .mkv output"
            ) from error
        copy_tags(stream, copy)
        self._copies[stream.index] = copy

    def _attach_cover(self, stream: Any) -> None:
        """MKV keeps a cover as an attachment. Players find it by the name "cover"."""
        kind = "jpeg" if stream.codec_context.name == "mjpeg" else stream.codec_context.name
        default_name = f"cover.{'jpg' if kind == 'jpeg' else kind}"
        name = PurePath(stream.metadata.get("filename", default_name)).name
        self._target.add_attachment(name, f"image/{kind}", _attached_picture(self._source, stream.index))

    def copy(self, packet: Packet[Any]) -> None:
        copy = self._copies.get(packet.stream.index)
        # The demuxer ends each stream with an empty packet.
        if copy is None or packet.size == 0:
            return
        packet.stream = copy
        self._target.mux(packet)

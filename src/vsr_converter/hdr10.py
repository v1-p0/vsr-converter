# ABOUTME: Reads HDR10 metadata and builds the message for an HEVC (SEI) or AV1 (OBU) stream and adds it to key frames.
# ABOUTME: PyAV cannot pass this metadata to an encoder, so it is written into the stream here.
import re
import struct
from dataclasses import dataclass
from typing import Any

from av.packet import Packet

# Display P3 primaries in the order green, blue, red, then the D65 white point. Unit: 0.00002.
# TrueHDR keeps colours close to BT.709, which is inside P3.
_P3_D65 = (13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450)
_MASTERING_DISPLAY, _CONTENT_LIGHT_LEVEL = 137, 144
_PREFIX_SEI = bytes([39 << 1, 1])
# AV1 block (OBU) types, and the metadata types inside a metadata block.
_OBU_SEQUENCE_HEADER, _OBU_TEMPORAL_DELIMITER, _OBU_METADATA = 1, 2, 5
_AV1_LIGHT_LEVEL, _AV1_MASTERING_DISPLAY = 1, 2


@dataclass(frozen=True)
class HdrMetadata:
    """Brightness data of HDR video. A part that the source does not have is None."""

    # x and y of green, blue, red and white in units of 0.00002, then the highest and the lowest
    # luminance in units of 0.0001 nit. HEVC stores the same numbers.
    display: tuple[int, ...] | None
    # Brightest pixel and highest frame average in nits. 0 means unknown.
    light: tuple[int, int] | None


NO_METADATA = HdrMetadata(None, None)


def truehdr_metadata(peak: int) -> HdrMetadata:
    # TrueHDR never goes over the peak. The highest frame average is not known.
    return HdrMetadata((*_P3_D65, peak * 10_000, 1), (peak, 0))


def read_metadata(display: bytes | None, light: bytes | None) -> HdrMetadata:
    """Read the FFmpeg structures AVMasteringDisplayMetadata and AVContentLightMetadata."""
    result: tuple[int, ...] | None = None
    if display and len(display) >= 88:
        *numbers, has_primaries, has_luminance = struct.unpack_from("=22i", display)
        fractions = list(zip(numbers[::2], numbers[1::2], strict=True))
        if has_primaries and has_luminance and all(bottom > 0 <= top for top, bottom in fractions):
            red, green, blue, white = (
                [round(top * 50_000 / bottom) for top, bottom in fractions[i : i + 2]] for i in range(0, 8, 2)
            )
            lowest, highest = (round(top * 10_000 / bottom) for top, bottom in fractions[8:])
            values = (*green, *blue, *red, *white, highest, lowest)
            if max(values[:8]) < 2**16 and max(values) < 2**32:
                result = values
    levels = struct.unpack_from("=2I", light) if light and len(light) >= 8 else None
    return HdrMetadata(result, (min(levels[0], 65535), min(levels[1], 65535)) if levels else None)


def hdr10_sei(metadata: HdrMetadata) -> bytes:
    """Return an HEVC message with the mastering display and the content light level."""
    body = b""
    if metadata.display:
        body += bytes([_MASTERING_DISPLAY, 24]) + struct.pack(">8H2I", *metadata.display)
    if metadata.light:
        body += bytes([_CONTENT_LIGHT_LEVEL, 4]) + struct.pack(">2H", *metadata.light)
    if not body:
        return b""
    # A 3 after two zero bytes stops the data from looking like a start code.
    escaped = re.sub(rb"\x00\x00(?=[\x00-\x03])", b"\x00\x00\x03", body + b"\x80")
    return b"\x00\x00\x00\x01" + _PREFIX_SEI + escaped


def hdr10_obu(metadata: HdrMetadata) -> bytes:
    """Return the AV1 blocks with the mastering display and the content light level."""
    blocks = b""
    if metadata.display:
        *colours, highest, lowest = metadata.display
        green, blue, red, white = (colours[i : i + 2] for i in range(0, 8, 2))
        # AV1 has the colours in units of 1/65536, the highest luminance in 1/256 nit and the lowest in 1/16384 nit.
        values = [min(round(value * 65536 / 50_000), 65535) for value in (*red, *green, *blue, *white)]
        luminance = min(round(highest * 256 / 10_000), 2**32 - 1), min(round(lowest * 16384 / 10_000), 2**32 - 1)
        blocks += _metadata_obu(_AV1_MASTERING_DISPLAY, struct.pack(">8H2I", *values, *luminance))
    if metadata.light:
        blocks += _metadata_obu(_AV1_LIGHT_LEVEL, struct.pack(">2H", *metadata.light))
    return blocks


def _metadata_obu(kind: int, payload: bytes) -> bytes:
    # The 2 in the first byte says that a size follows. The last byte marks the end of the payload.
    body = bytes([kind]) + payload + b"\x80"
    return bytes([_OBU_METADATA << 3 | 2, len(body)]) + body


def insert_after_sequence_header(data: bytes, message: bytes) -> bytes:
    """Insert AV1 blocks at the first place where the standard permits metadata."""
    position = 0
    while position < len(data) and data[position] >> 3 & 15 in (_OBU_TEMPORAL_DELIMITER, _OBU_SEQUENCE_HEADER):
        # Bit 2 marks an extension byte. The size has 7 bits in each byte, the lowest bits first.
        start = position + (2 if data[position] & 4 else 1)
        size = shift = 0
        while True:
            byte = data[start]
            start += 1
            size |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                break
        position = start + size
    return data[:position] + message + data[position:]


def add_to_key_frame(packet: Packet[Any], codec: str, metadata: HdrMetadata) -> Packet[Any]:
    if not packet.is_keyframe:
        return packet
    data = bytes(packet)
    data = insert_after_sequence_header(data, hdr10_obu(metadata)) if codec == "av1" else hdr10_sei(metadata) + data
    result: Packet[Any] = Packet(data)
    result.stream, result.time_base = packet.stream, packet.time_base
    result.pts, result.dts, result.duration = packet.pts, packet.dts, packet.duration
    result.is_keyframe = True
    return result

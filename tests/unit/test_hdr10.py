# ABOUTME: Unit tests for the HDR10 metadata message that goes into the HEVC or AV1 stream.
# ABOUTME: These tests need no GPU. They compare with byte values worked out from the standard.
import struct

from vsr_converter.hdr10 import (
    HdrMetadata,
    hdr10_obu,
    hdr10_sei,
    insert_after_sequence_header,
    read_metadata,
    truehdr_metadata,
)


def test_message_holds_the_display_and_the_light_level() -> None:
    message = hdr10_sei(truehdr_metadata(1000))
    # Start code, then NAL type 39 (prefix SEI).
    assert message[:6] == bytes.fromhex("00000001 4e01")
    body = message[6:].replace(b"\x00\x00\x03", b"\x00\x00")
    assert body[:2] == bytes([137, 24])
    values = struct.unpack(">8H2I", body[2:26])
    assert values[:8] == (13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450)
    assert values[8:] == (1000 * 10_000, 1)
    assert body[26:28] == bytes([144, 4])
    assert struct.unpack(">2H", body[28:32]) == (1000, 0)
    assert body[32:] == b"\x80"


def test_message_never_contains_a_start_code() -> None:
    for peak in range(400, 2001):
        payload = hdr10_sei(truehdr_metadata(peak))[4:]
        assert not any(code in payload for code in (b"\x00\x00\x00", b"\x00\x00\x01", b"\x00\x00\x02"))


def test_av1_message_holds_the_display_and_the_light_level() -> None:
    message = hdr10_obu(truehdr_metadata(1000))
    # Metadata OBU (type 5) with a size field, then metadata type 2: mastering display.
    assert message[:3] == bytes([0x2A, 26, 2])
    values = struct.unpack(">8H2I", message[3:27])
    # Red, green, blue and white point in units of 1/65536.
    assert values[:8] == (44564, 20972, 17367, 45220, 9830, 3932, 20493, 21561)
    assert values[8:] == (1000 * 256, 2)
    assert message[27:28] == b"\x80"
    # Metadata type 1: content light level.
    assert message[28:] == bytes([0x2A, 6, 1]) + struct.pack(">2H", 1000, 0) + b"\x80"


def test_av1_message_goes_behind_the_sequence_header() -> None:
    delimiter, header, frame = b"\x12\x00", b"\x0a\x02\xaa\xbb", b"\x32\x81\x01" + bytes(129)
    assert insert_after_sequence_header(delimiter + header + frame, b"NEW") == delimiter + header + b"NEW" + frame
    # The muxer can keep the sequence header outside of the packets.
    assert insert_after_sequence_header(delimiter + frame, b"NEW") == delimiter + b"NEW" + frame


def ffmpeg_display(*, has_primaries: int = 1, has_luminance: int = 1) -> bytes:
    """AVMasteringDisplayMetadata: fractions for red, green, blue, white, then the lowest and highest luminance."""
    colours = (34000, 16000, 13250, 34500, 7500, 3000, 15635, 16450)
    fractions = [number for value in colours for number in (value, 50000)]
    return struct.pack("=22i", *fractions, 50, 10_000, 40_000_000, 10_000, has_primaries, has_luminance)


def test_source_metadata_is_read_and_written_again() -> None:
    metadata = read_metadata(ffmpeg_display(), struct.pack("=2I", 1200, 300))
    assert metadata.light == (1200, 300)
    assert metadata.display == (13250, 34500, 7500, 3000, 34000, 16000, 15635, 16450, 40_000_000, 50)
    body = hdr10_sei(metadata)[6:].replace(b"\x00\x00\x03", b"\x00\x00")
    assert struct.unpack(">8H2I", body[2:26]) == metadata.display
    assert struct.unpack(">2H", body[28:32]) == (1200, 300)


def test_missing_parts_are_not_invented() -> None:
    assert read_metadata(None, None) == HdrMetadata(None, None)
    assert read_metadata(ffmpeg_display(has_luminance=0), None) == HdrMetadata(None, None)
    only_light = HdrMetadata(None, (1000, 400))
    assert hdr10_sei(only_light)[6:8] == bytes([144, 4])
    assert hdr10_obu(only_light)[2] == 1
    assert hdr10_sei(HdrMetadata(None, None)) == hdr10_obu(HdrMetadata(None, None)) == b""

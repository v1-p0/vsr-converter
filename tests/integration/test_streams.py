# ABOUTME: Integration tests for copying audio, subtitles, attachments, chapters and tags with real files.
# ABOUTME: These tests need no GPU: they copy everything except the main video stream.
from pathlib import Path
from typing import Any

import av
import pytest
from av.stream import Disposition

from tests.conftest import MakeClip, Probe, run_ffmpeg
from vsr_converter.errors import ConversionError
from vsr_converter.streams import StreamCopier, main_video_stream


def copy_other_streams(source_path: Path, target_path: Path) -> list[str]:
    with av.open(source_path) as source, av.open(target_path, "w") as target:
        copier = StreamCopier(source, target, skip=main_video_stream(source))
        for packet in source.demux():
            copier.copy(packet)
    return copier.warnings


def by_type(info: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [stream for stream in info["streams"] if stream["codec_type"] == kind]


def test_tags_dispositions_and_packets_are_kept(rich_clip: Path, tmp_path: Path, probe: Probe) -> None:
    target = tmp_path / "copy.mkv"
    assert copy_other_streams(rich_clip, target) == []
    before, after = probe(rich_clip), probe(target)
    first, second = by_type(after, "audio")
    assert (first["tags"]["language"], second["tags"]["language"]) == ("cze", "eng")
    assert second["tags"]["title"] == "Commentary"
    assert second["disposition"]["comment"] == 1
    assert [s["nb_read_frames"] for s in by_type(after, "audio")] == [
        s["nb_read_frames"] for s in by_type(before, "audio")
    ]
    (subtitle,) = by_type(after, "subtitle")
    assert (subtitle["tags"]["language"], subtitle["disposition"]["forced"]) == ("cze", 1)
    (attachment,) = by_type(after, "attachment")
    assert (attachment["tags"]["filename"], attachment["tags"]["mimetype"]) == ("font.ttf", "font/ttf")
    assert [chapter["tags"]["title"] for chapter in after["chapters"]] == ["One", "Two"]
    assert after["format"]["tags"]["title"] == "Rich clip"


def test_codec_that_the_container_cannot_hold_is_an_error(rich_clip: Path, tmp_path: Path) -> None:
    with pytest.raises(ConversionError, match=r"\.mkv"):
        copy_other_streams(rich_clip, tmp_path / "copy.mp4")


def test_file_without_video_is_an_error(make_clip: MakeClip) -> None:
    path = make_clip("audio.mka", "-c:a", "aac", source="sine=440:d=1")
    with av.open(path) as source, pytest.raises(ConversionError, match="no video"):
        main_video_stream(source)


@pytest.mark.parametrize("image", ["cover.png", "cover.jpg"])
@pytest.mark.parametrize(("first", "second"), [("mp4", "mp4"), ("mp4", "mkv"), ("mkv", "mkv"), ("mkv", "mp4")])
def test_cover_art_is_kept(first: str, second: str, image: str, make_clip: MakeClip, tmp_path: Path) -> None:
    cover = make_clip(image, "-frames:v", "1", source="color=red:s=64x64")
    source, target = tmp_path / f"source.{first}", tmp_path / f"copy.{second}"
    inputs = ("-i", make_clip("clip.mkv"), "-i", make_clip("tone.mka", "-c:a", "aac", source="sine=440:d=1"))
    if first == "mkv":
        mimetype = "image/png" if image.endswith("png") else "image/jpeg"
        run_ffmpeg(*inputs, "-c", "copy", "-attach", cover, "-metadata:s:t", f"mimetype={mimetype}", source)
    else:
        maps = ("-map", "0", "-map", "1", "-map", "2", "-disposition:v:1", "attached_pic")
        run_ffmpeg(*inputs, "-i", cover, *maps, "-c", "copy", source)
    assert copy_other_streams(source, target) == []
    with av.open(target) as container:
        (stream,) = [s for s in container.streams.video if s.disposition & Disposition.attached_pic]
        packet = next(p for p in container.demux(stream) if p.size)
        assert bytes(packet) == cover.read_bytes()

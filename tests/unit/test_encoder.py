# ABOUTME: Unit tests for the choice of the encoder: codec, GPU or CPU, and the encoder options.
# ABOUTME: Simulated GPUs answer what each RTX generation can encode, so these tests need no GPU.
from collections.abc import Callable

import numpy as np
import pytest
from av.video.frame import VideoFrame

from vsr_converter.encoder import EncoderChoice, choose_encoder, encoder_options
from vsr_converter.errors import ConversionError
from vsr_converter.settings import Settings

GpuTest = Callable[[str, str, int, int], bool]
HEVC_FORMATS = {"nv12", "p010le", "yuv444p", "yuv444p10msble"}
# Encoder -> pixel formats and largest side, from the NVIDIA documentation.
RTX_30 = {"h264_nvenc": ({"nv12", "yuv444p"}, 4096), "hevc_nvenc": (HEVC_FORMATS, 8192)}
RTX_40 = {**RTX_30, "av1_nvenc": ({"nv12", "p010le"}, 8192)}
RTX_50 = {
    **RTX_40,
    "h264_nvenc": ({"nv12", "p010le", "nv16", "p210le", "yuv444p"}, 4096),
    "hevc_nvenc": (HEVC_FORMATS | {"nv16", "p210le"}, 8192),
}


def gpu(card: dict[str, tuple[set[str], int]]) -> GpuTest:
    def supports(name: str, pixel_format: str, width: int, height: int) -> bool:
        formats, largest = card.get(name, (set[str](), 0))
        return pixel_format in formats and max(width, height) <= largest

    return supports


def choose(
    settings: Settings, card: dict[str, tuple[set[str], int]], bits: int = 8, size: tuple[int, int] = (3840, 2160)
) -> EncoderChoice:
    return choose_encoder(settings, bits, *size, gpu_supports=gpu(card))


@pytest.mark.parametrize(
    ("codec", "bits", "card", "name", "pixel_format"),
    [
        ("hevc", 8, RTX_30, "hevc_nvenc", "nv12"),
        ("hevc", 10, RTX_40, "hevc_nvenc", "p010le"),
        ("h264", 8, RTX_40, "h264_nvenc", "nv12"),
        ("h264", 10, RTX_40, "libx264", "yuv420p10le"),
        ("h264", 10, RTX_50, "h264_nvenc", "p010le"),
        ("av1", 10, RTX_40, "av1_nvenc", "p010le"),
        ("av1", 8, RTX_30, "libsvtav1", "yuv420p"),
    ],
)
def test_auto_uses_the_gpu_if_it_can_do_the_job(
    codec: str, bits: int, card: dict[str, tuple[set[str], int]], name: str, pixel_format: str
) -> None:
    choice = choose(Settings(codec=codec), card, bits)
    assert (choice.name, choice.pixel_format) == (name, pixel_format)
    assert choice.on_gpu == name.endswith("nvenc")
    # The user must know why the conversion is slow.
    assert (choice.warning is None) == choice.on_gpu


@pytest.mark.parametrize(
    ("chroma", "bits", "card", "name", "pixel_format", "frame_format"),
    [
        ("444", 8, RTX_30, "hevc_nvenc", "yuv444p", "yuv444p"),
        ("444", 10, RTX_40, "hevc_nvenc", "yuv444p10msble", "yuv444p10msble"),
        ("422", 8, RTX_40, "libx265", "yuv422p", "yuv422p"),
        ("422", 10, RTX_40, "libx265", "yuv422p10le", "yuv422p10le"),
        # NVENC wants U and V in one plane. PyAV makes it from separate planes.
        ("422", 8, RTX_50, "hevc_nvenc", "nv16", "yuv422p"),
        ("422", 10, RTX_50, "hevc_nvenc", "p210le", "yuv422p10le"),
    ],
)
def test_chroma_selects_the_pixel_format(
    chroma: str, bits: int, card: dict[str, tuple[set[str], int]], name: str, pixel_format: str, frame_format: str
) -> None:
    choice = choose(Settings(chroma=chroma), card, bits)
    assert (choice.name, choice.pixel_format, choice.frame_format) == (name, pixel_format, frame_format)
    assert (choice.warning is None) == choice.on_gpu


def test_only_420_pictures_stay_in_gpu_memory() -> None:
    assert choose(Settings(), RTX_50).frame_format is None
    assert choose(Settings(encoder="cpu"), RTX_50).frame_format == "yuv420p"


@pytest.mark.parametrize(("bits", "planar", "packed"), [(8, "yuv422p", "nv16"), (10, "yuv422p10le", "p210le")])
def test_pyav_packs_422_planes_without_a_change(bits: int, planar: str, packed: str) -> None:
    dtype, top = (np.uint8, 256) if bits == 8 else (np.uint16, 1024)
    planes = [np.random.default_rng(n).integers(0, top, (64, w), dtype) for n, w in enumerate((128, 64, 64))]
    frame = VideoFrame.from_dlpack(planes, format=planar).reformat(format=packed)
    luma, chroma = (np.frombuffer(p, dtype).reshape(64, -1)[:, :128] >> (0 if bits == 8 else 6) for p in frame.planes)
    assert (luma == planes[0]).all()
    assert (chroma[:, ::2] == planes[1]).all() and (chroma[:, 1::2] == planes[2]).all()


@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_a_picture_that_is_too_large_uses_the_cpu(codec: str) -> None:
    choice = choose(Settings(codec=codec), RTX_50, size=(10240, 4320))
    assert not choice.on_gpu
    assert choice.warning and "10240x4320" in choice.warning and "play" in choice.warning


def test_gpu_only_is_an_error_if_the_gpu_cannot_do_the_job() -> None:
    with pytest.raises(ConversionError, match="--encoder cpu"):
        choose(Settings(codec="av1", encoder="gpu"), RTX_30)
    assert choose(Settings(codec="av1", encoder="gpu"), RTX_40).on_gpu


def test_cpu_is_used_on_request_without_a_warning() -> None:
    choice = choose(Settings(codec="hevc", encoder="cpu"), RTX_50, bits=10)
    assert (choice.name, choice.pixel_format, choice.on_gpu, choice.warning) == ("libx265", "yuv420p10le", False, None)


def test_quality_has_the_same_meaning_for_every_encoder() -> None:
    def options(name: str) -> dict[str, str]:
        codec = {"libx264": "h264", "libx265": "hevc", "libsvtav1": "av1"}.get(name, name.split("_")[0])
        return encoder_options(name, Settings(codec=codec, cq=17, preset="p7"), 1920, 1080, 24)

    assert options("hevc_nvenc")["cq"] == options("h264_nvenc")["cq"] == "17"
    assert options("libx264")["crf"] == options("libx265")["crf"] == "17"
    # AV1 has a scale from 0 to 63 instead of 51.
    assert options("av1_nvenc")["cq"] == options("libsvtav1")["crf"] == "21"
    assert options("hevc_nvenc")["preset"] == "p7"
    assert options("libx264")["preset"] == options("libx265")["preset"] == "slower"
    assert options("libsvtav1")["preset"] == "4"
    assert "tier" not in options("h264_nvenc")
    # With an explicit AV1 level, NVENC refuses the bitrate that a high quality needs.
    assert "level" not in options("av1_nvenc") and "maxrate" in options("av1_nvenc")

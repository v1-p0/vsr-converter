# ABOUTME: Conversion settings with validation: effects, scale, codec and encoder quality.
# ABOUTME: Has no GPU imports, so the command line can check options quickly.
from dataclasses import dataclass

from vsr_converter.errors import ConversionError
from vsr_converter.timing import KEEP_SOURCE, parse_fps

LEVELS = ("low", "medium", "high", "ultra")
UPSCALE_QUALITIES = ("bicubic", *LEVELS, *(f"highbitrate-{level}" for level in LEVELS))
RESTORE_QUALITIES = tuple(f"{mode}-{level}" for mode in ("denoise", "deblur") for level in LEVELS)
NO_VSR = "none"
QUALITIES = (*UPSCALE_QUALITIES, *RESTORE_QUALITIES, NO_VSR)
SCALES = (1, 2, 3, 4)
# Setting -> lowest and highest value that NVIDIA TrueHDR accepts.
HDR_RANGES = {
    "hdr_peak": (400, 2000),
    "hdr_contrast": (0, 200),
    "hdr_saturation": (0, 200),
    "hdr_middle_gray": (10, 100),
}
FPS_QUALITIES = ("low", "medium", "high")
CODECS = ("hevc", "h264", "av1")
CHROMAS = ("420", "422", "444")
ENCODERS = ("auto", "gpu", "cpu")
DEINTERLACE_MODES = ("double", "single", "off")
PRESETS = tuple(f"p{number}" for number in range(1, 8))


@dataclass(frozen=True)
class Settings:
    quality: str = "high"
    scale: int = 2
    codec: str = "hevc"
    encoder: str = "auto"
    chroma: str = "420"
    cq: int = 19
    preset: str = "p5"
    ten_bit: bool = False
    deinterlace: str = "double"
    fps: str = KEEP_SOURCE
    fps_quality: str = "medium"
    hdr: bool = False
    hdr_peak: int = 1000
    hdr_contrast: int = 100
    hdr_saturation: int = 100
    hdr_middle_gray: int = 50

    def __post_init__(self) -> None:
        if self.quality not in QUALITIES:
            raise ConversionError(f"unknown quality '{self.quality}'")
        if self.scale not in SCALES:
            raise ConversionError(f"scale must be one of {SCALES}, not {self.scale}")
        if self.codec not in CODECS:
            raise ConversionError(f"codec must be one of {CODECS}, not '{self.codec}'")
        if self.encoder not in ENCODERS:
            raise ConversionError(f"encoder must be one of {ENCODERS}, not '{self.encoder}'")
        if self.codec == "h264" and self.hdr:
            raise ConversionError("players do not support HDR in H.264: use --codec hevc or av1")
        if self.chroma not in CHROMAS:
            raise ConversionError(f"chroma must be one of {CHROMAS}, not '{self.chroma}'")
        if self.codec == "av1" and self.chroma != "420":
            raise ConversionError("the AV1 encoders have no 4:2:2 and 4:4:4: use --chroma 420, or --codec hevc or h264")
        # NVENC reads 0 as "automatic", so it is not a quality value.
        if not 1 <= self.cq <= 51:
            raise ConversionError(f"cq must be from 1 to 51, not {self.cq}")
        if self.preset not in PRESETS:
            raise ConversionError(f"preset must be from p1 to p7, not '{self.preset}'")
        for name, (lowest, highest) in HDR_RANGES.items():
            if not lowest <= getattr(self, name) <= highest:
                raise ConversionError(f"{name} must be from {lowest} to {highest}, not {getattr(self, name)}")
        if self.deinterlace not in DEINTERLACE_MODES:
            raise ConversionError(f"deinterlace must be one of {DEINTERLACE_MODES}, not '{self.deinterlace}'")
        parse_fps(self.fps)
        if self.fps_quality not in FPS_QUALITIES:
            raise ConversionError(f"fps_quality must be one of {FPS_QUALITIES}, not '{self.fps_quality}'")
        if self.quality == NO_VSR and not self.hdr and self.fps == KEEP_SOURCE:
            raise ConversionError("quality 'none' does nothing without --hdr or --fps")
        if self.quality == NO_VSR and self.scale != 1:
            raise ConversionError("quality 'none' keeps the picture size: use it with --scale 1")
        if self.quality in RESTORE_QUALITIES and self.scale != 1:
            raise ConversionError(f"quality '{self.quality}' keeps the picture size: use it with --scale 1")
        if self.quality in UPSCALE_QUALITIES and self.scale == 1:
            raise ConversionError(f"quality '{self.quality}' enlarges the picture: use --scale 2, 3 or 4")

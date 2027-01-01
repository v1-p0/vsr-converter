# ABOUTME: Describes how a video stores colour: YUV matrix, code value range and bit depth.
# ABOUTME: Picks sensible values when the source has no colour tags.
from dataclasses import dataclass

from vsr_converter.errors import ConversionError

# Numbers are the FFmpeg AVColor* values, which follow ITU-T H.273.
UNSPECIFIED = 2
LIMITED, FULL = 1, 2
MATRIX_BT709, MATRIX_BT470BG, MATRIX_SMPTE170M, MATRIX_BT2020_NCL = 1, 5, 6, 9
PQ, HLG = 16, 18
HDR_TRANSFERS = (PQ, HLG)
PRIMARIES_BT2020 = 9
# BT.709, unspecified and the two SD variants, which are close to BT.709.
SDR_PRIMARIES = (1, UNSPECIFIED, 5, 6)
# Matrix value -> weights of red and blue in luma.
LUMA_WEIGHTS = {
    MATRIX_BT709: (0.2126, 0.0722),
    MATRIX_BT470BG: (0.299, 0.114),
    MATRIX_SMPTE170M: (0.299, 0.114),
    MATRIX_BT2020_NCL: (0.2627, 0.0593),
}


@dataclass(frozen=True)
class ColorSpec:
    matrix: int
    color_range: int
    primaries: int
    transfer: int
    bit_depth: int

    @property
    def is_hdr(self) -> bool:
        return self.transfer in HDR_TRANSFERS

    @property
    def weights(self) -> tuple[float, float]:
        return LUMA_WEIGHTS[self.matrix]

    @property
    def max_code(self) -> int:
        return 2**self.bit_depth - 1

    @property
    def luma_offset(self) -> int:
        return 0 if self.color_range == FULL else 16 << (self.bit_depth - 8)

    @property
    def luma_scale(self) -> int:
        return self.max_code if self.color_range == FULL else 219 << (self.bit_depth - 8)

    @property
    def chroma_offset(self) -> int:
        return 1 << (self.bit_depth - 1)

    @property
    def chroma_scale(self) -> int:
        return self.max_code if self.color_range == FULL else 224 << (self.bit_depth - 8)


HDR10 = ColorSpec(MATRIX_BT2020_NCL, LIMITED, PRIMARIES_BT2020, PQ, bit_depth=10)


def check_hdr_source(spec: ColorSpec) -> None:
    if spec.primaries not in SDR_PRIMARIES:
        raise ConversionError("--hdr needs a source with normal BT.709 colours, but this one has a wide colour range")


def resolve_color(
    *, matrix: int, color_range: int, primaries: int, transfer: int, height: int, bit_depth: int
) -> ColorSpec:
    # Players make the same guesses: HDR video uses BT.2020, and small video uses the SD matrix.
    if matrix == UNSPECIFIED and transfer in HDR_TRANSFERS:
        matrix = MATRIX_BT2020_NCL
    elif matrix == UNSPECIFIED:
        matrix = MATRIX_SMPTE170M if height <= 576 else MATRIX_BT709
    if matrix not in LUMA_WEIGHTS:
        raise ConversionError(f"colour matrix {matrix} is not supported")
    return ColorSpec(matrix, FULL if color_range == FULL else LIMITED, primaries, transfer, bit_depth)

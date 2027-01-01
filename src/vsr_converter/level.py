# ABOUTME: Chooses the codec level for a picture size and frame rate, with the bitrate limit of that level.
# ABOUTME: A level that is too high stops some players. Without a limit, NVENC caps high quality too early.
from fractions import Fraction

# Codec -> level, largest picture in pixels, pixels per second, bitrate in kbit/s.
# HEVC and AV1 have the limits of the "High" tier, H.264 those of the "High" profile.
# Lower levels are left out because every current player supports 4.0.
LEVELS = {
    # ITU-T H.265, annex A.
    "hevc": (
        ("4.0", 2_228_224, 66_846_720, 30_000),
        ("4.1", 2_228_224, 133_693_440, 50_000),
        ("5.0", 8_912_896, 267_386_880, 100_000),
        ("5.1", 8_912_896, 534_773_760, 160_000),
        ("5.2", 8_912_896, 1_069_547_520, 240_000),
        ("6.0", 35_651_584, 1_069_547_520, 240_000),
        ("6.1", 35_651_584, 2_139_095_040, 480_000),
        ("6.2", 35_651_584, 4_278_190_080, 800_000),
    ),
    # ITU-T H.264, annex A. The standard counts blocks of 256 pixels.
    "h264": (
        ("4.0", 2_097_152, 62_914_560, 25_000),
        ("4.1", 2_097_152, 62_914_560, 62_500),
        ("4.2", 2_228_224, 133_693_440, 62_500),
        ("5.0", 5_652_480, 150_994_944, 168_750),
        ("5.1", 9_437_184, 251_658_240, 300_000),
        ("5.2", 9_437_184, 530_841_600, 300_000),
        ("6.0", 35_651_584, 1_069_547_520, 300_000),
        ("6.1", 35_651_584, 2_139_095_040, 600_000),
        ("6.2", 35_651_584, 4_278_190_080, 1_000_000),
    ),
    # AV1 specification, annex A.
    "av1": (
        ("4.0", 2_359_296, 70_778_880, 30_000),
        ("4.1", 2_359_296, 141_557_760, 50_000),
        ("5.0", 8_912_896, 267_386_880, 100_000),
        ("5.1", 8_912_896, 534_773_760, 160_000),
        ("5.2", 8_912_896, 1_069_547_520, 240_000),
        ("6.0", 35_651_584, 1_069_547_520, 240_000),
        ("6.1", 35_651_584, 2_139_095_040, 480_000),
        ("6.2", 35_651_584, 4_278_190_080, 800_000),
    ),
}


def choose_level(codec: str, width: int, height: int, rate: Fraction | int) -> tuple[str, int]:
    """Return the lowest level that fits and its bitrate limit in bit/s."""
    pixels, levels = width * height, LEVELS[codec]
    for level, max_pixels, max_pixel_rate, kilobits in levels:
        if pixels <= max_pixels and pixels * rate <= max_pixel_rate:
            return level, kilobits * 1_000
    level, _, _, kilobits = levels[-1]
    return level, kilobits * 1_000

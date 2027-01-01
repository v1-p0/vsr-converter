# ABOUTME: Plans the times of generated frames: a multiple of the source rate or a fixed target rate.
# ABOUTME: Uses exact fractions, so long videos do not drift away from their audio.
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from vsr_converter.errors import ConversionError

KEEP_SOURCE = "source"
MIN_FACTOR, MAX_FACTOR = 2, 8
MAX_FPS = 480


@dataclass(frozen=True)
class Slot:
    """One output frame. Position 0 is the earlier source frame, and 1 would be the later one."""

    position: Fraction
    pts: int


class Timing(Protocol):
    @property
    def time_base(self) -> Fraction: ...
    def rate(self, source_rate: Fraction) -> Fraction: ...
    def between(self, start: int, end: int) -> list[Slot]:
        """Plan the output from the source frame at `start` up to, but without, the one at `end`."""
        ...

    def after(self, last: int, duration: int) -> list[Slot]:
        """Hold the last source frame, so that the video keeps its duration."""
        ...


class MultiplyTiming:
    """Divides each source interval into equal parts. Variable frame rate stays variable."""

    def __init__(self, factor: int, source_time_base: Fraction) -> None:
        self._factor = factor
        self.time_base = source_time_base / factor

    def rate(self, source_rate: Fraction) -> Fraction:
        return source_rate * self._factor

    def between(self, start: int, end: int) -> list[Slot]:
        first = start * self._factor
        if end <= start:
            return [Slot(Fraction(0), first)]
        return [Slot(Fraction(k, self._factor), first + k * (end - start)) for k in range(self._factor)]

    def after(self, last: int, duration: int) -> list[Slot]:
        return [Slot(Fraction(0), slot.pts) for slot in self.between(last, last + duration)]


class GridTiming:
    """Puts output frames at a constant rate. Variable frame rate becomes constant."""

    def __init__(self, target_rate: Fraction, source_time_base: Fraction) -> None:
        self._rate = target_rate
        self._source_time_base = source_time_base
        self.time_base = 1 / target_rate
        # Containers round source times. A slot this close to a source frame shows that real frame.
        self._tolerance = max(source_time_base, 1 / (20 * target_rate))

    def rate(self, source_rate: Fraction) -> Fraction:
        return self._rate

    def between(self, start: int, end: int) -> list[Slot]:
        begin, finish = start * self._source_time_base, end * self._source_time_base
        first = math.ceil((begin - self._tolerance) * self._rate)
        stop = math.ceil((finish - self._tolerance) * self._rate)
        slots: list[Slot] = []
        for number in range(first, stop):
            offset = number / self._rate - begin
            position = Fraction(0) if offset <= self._tolerance else offset / (finish - begin)
            slots.append(Slot(position, number))
        return slots

    def after(self, last: int, duration: int) -> list[Slot]:
        return [Slot(Fraction(0), slot.pts) for slot in self.between(last, last + duration)]


def parse_fps(text: str) -> int | Fraction | None:
    """Return a factor for "2x", a rate for "60" or "59.94", and None for "source"."""
    if text == KEEP_SOURCE:
        return None
    try:
        if text.endswith("x"):
            factor = int(text[:-1])
            if MIN_FACTOR <= factor <= MAX_FACTOR:
                return factor
        else:
            rate = _exact_rate(Fraction(text))
            if 1 <= rate <= MAX_FPS:
                return rate
    except ValueError, ZeroDivisionError:
        pass
    raise ConversionError(
        f"fps '{text}' is not valid: use {MIN_FACTOR}x to {MAX_FACTOR}x, a rate up to {MAX_FPS}, or '{KEEP_SOURCE}'"
    )


def _exact_rate(rate: Fraction) -> Fraction:
    """Turn a rounded TV rate such as 59.94 or 23.976 into the exact one."""
    exact = Fraction(math.ceil(rate) * 1000, 1001)
    return exact if abs(rate - exact) < Fraction(1, 200) else rate


def make_timing(fps: str, source_rate: Fraction, source_time_base: Fraction) -> Timing | None:
    """Return None if the source frames stay as they are."""
    value = parse_fps(fps)
    if isinstance(value, int):
        return MultiplyTiming(value, source_time_base)
    if value is None or value <= source_rate:
        return None
    return GridTiming(value, source_time_base)

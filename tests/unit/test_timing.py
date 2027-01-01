# ABOUTME: Unit tests for output frame times: multiplied frame rate, fixed target rate and variable input.
# ABOUTME: These tests need no GPU.
import itertools
from fractions import Fraction

import pytest

from vsr_converter.errors import ConversionError
from vsr_converter.timing import GridTiming, MultiplyTiming, Slot, Timing, make_timing, parse_fps

MS = Fraction(1, 1000)


def all_slots(timing: Timing, times: list[int], last_duration: int) -> list[Slot]:
    slots = [slot for start, end in itertools.pairwise(times) for slot in timing.between(start, end)]
    return slots + timing.after(times[-1], last_duration)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("source", None),
        ("2x", 2),
        ("60", Fraction(60)),
        ("59.94", Fraction(60000, 1001)),
        ("23.976", Fraction(24000, 1001)),
        ("60000/1001", Fraction(60000, 1001)),
        ("47.5", Fraction(95, 2)),
    ],
)
def test_parse(text: str, value: int | Fraction | None) -> None:
    result = parse_fps(text)
    assert result == value and type(result) is type(value)


@pytest.mark.parametrize("text", ["1x", "9x", "0", "-5", "fast", "1/0", "1000", "nan", "x"])
def test_parse_errors(text: str) -> None:
    with pytest.raises(ConversionError, match="fps"):
        parse_fps(text)


def test_doubling_keeps_the_duration_and_the_source_times() -> None:
    timing = MultiplyTiming(2, MS)
    assert timing.time_base == Fraction(1, 2000)
    assert all_slots(timing, [0, 42, 83], 42) == [
        *(Slot(Fraction(0), 0), Slot(Fraction(1, 2), 42)),
        *(Slot(Fraction(0), 84), Slot(Fraction(1, 2), 125)),
        *(Slot(Fraction(0), 166), Slot(Fraction(0), 208)),
    ]


def test_doubling_follows_variable_frame_rate() -> None:
    timing = MultiplyTiming(3, MS)
    assert [slot.pts for slot in timing.between(10, 40)] == [30, 60, 90]
    assert [slot.pts for slot in timing.between(40, 140)] == [120, 220, 320]


def test_repeated_source_time_gives_one_frame() -> None:
    assert MultiplyTiming(2, MS).between(10, 10) == [Slot(Fraction(0), 20)]


def test_target_rate_is_constant_and_covers_the_duration() -> None:
    times = [round(n * 1000 / 24) for n in range(24)]
    slots = all_slots(GridTiming(Fraction(60), MS), times, 42)
    assert [slot.pts for slot in slots] == list(range(60))
    assert all(0 <= slot.position < 1 for slot in slots)


def test_rounded_source_times_still_use_the_real_frames() -> None:
    times = [round(n * 1000 / 30) for n in range(30)]
    slots = all_slots(GridTiming(Fraction(60), MS), times, 33)
    assert len(slots) == 60
    assert [slot.position for slot in slots[::2]] == [0] * 30
    assert all(0.4 < slot.position < 0.6 for slot in slots[1:-1:2])


def test_target_rate_fills_gaps_in_variable_frame_rate() -> None:
    slots = GridTiming(Fraction(10), MS).between(100, 500)
    assert slots == [Slot(Fraction(n, 4), n + 1) for n in range(4)]


def test_target_that_is_not_higher_than_the_source_keeps_the_source() -> None:
    assert make_timing("60", Fraction(60000, 1001), MS) is not None
    assert make_timing("60", Fraction(60), MS) is None
    assert make_timing("30", Fraction(60), MS) is None
    assert make_timing("source", Fraction(24), MS) is None


def test_output_rate() -> None:
    doubled, fixed = make_timing("2x", Fraction(24), MS), make_timing("60", Fraction(24), MS)
    assert doubled and fixed
    assert (doubled.rate(Fraction(24)), fixed.rate(Fraction(24))) == (48, 60)

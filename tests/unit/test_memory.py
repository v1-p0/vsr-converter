# ABOUTME: Unit tests for the choice of a processing plan when the GPU has little free memory.
# ABOUTME: Simulated GPUs tell which plans fit, so these tests need no GPU.
from collections.abc import Callable

import pytest

from vsr_converter.errors import ConversionError
from vsr_converter.memory import NORMAL_PLAN, TRIAL_RESERVE, Plan, choose_plan, is_memory_short, plans
from vsr_converter.settings import Settings

GIGABYTE = 2**30


def gpu(fits: Callable[[Plan], bool]) -> Callable[[Plan, int], str | None]:
    """A GPU on which only some plans fit, with and without a reserve."""
    return lambda plan, reserve: None if fits(plan) else "out of memory"


@pytest.mark.parametrize(
    ("free", "width", "height", "short"),
    [
        (8, 3840, 2160, False),
        (4, 3840, 2160, True),
        (8, 7680, 4320, True),
        (24, 7680, 4320, False),
        (6, 1920, 1080, False),
    ],
)
def test_large_pictures_need_a_trial_only_if_memory_is_short(free: int, width: int, height: int, short: bool) -> None:
    assert is_memory_short(free * GIGABYTE, width, height) == short


def test_plans_start_with_the_best_result() -> None:
    assert plans(Settings(fps="2x")) == [
        NORMAL_PLAN,
        Plan(packed=True),
        Plan(packed=True, fps_quality="high"),
        Plan(packed=True, generate_first=True),
        Plan(packed=True, fps_quality="high", generate_first=True),
    ]


def test_plans_that_change_nothing_are_left_out() -> None:
    # The mode "high" needs the least memory at 8K. Without VSR there is no order to change.
    settings = Settings(quality="none", scale=1, fps="2x", fps_quality="high")
    assert plans(settings) == [NORMAL_PLAN, Plan(packed=True)]


def test_first_plan_that_fits_is_used_and_explained() -> None:
    settings = Settings(fps="2x")
    assert choose_plan(settings, "7680x4320", try_plan=gpu(lambda _: True)) == (NORMAL_PLAN, None)
    assert choose_plan(settings, "7680x4320", try_plan=gpu(lambda plan: plan.packed)) == (Plan(packed=True), None)
    plan, warning = choose_plan(settings, "7680x4320", try_plan=gpu(lambda plan: plan.fps_quality == "high"))
    assert plan.fps_quality == "high" and warning and "'high'" in warning
    plan, warning = choose_plan(settings, "7680x4320", try_plan=gpu(lambda plan: plan.generate_first))
    assert plan.generate_first and warning and "before" in warning and "'high'" not in warning
    plan, warning = choose_plan(
        settings, "7680x4320", try_plan=gpu(lambda plan: plan.generate_first and plan.fps_quality == "high")
    )
    assert plan.generate_first and warning and "before" in warning and "'high'" in warning


def test_no_plan_fits() -> None:
    with pytest.raises(ConversionError, match=r"7680x4320.*memory"):
        choose_plan(Settings(fps="2x"), "7680x4320", try_plan=gpu(lambda _: False))


def test_last_plan_is_tried_without_the_reserve() -> None:
    tried: list[tuple[Plan, int]] = []

    def try_plan(plan: Plan, reserve: int) -> str | None:
        tried.append((plan, reserve))
        return "out of memory" if reserve else None

    settings = Settings(quality="ultra", fps="2x", fps_quality="high")
    plan, warning = choose_plan(settings, "7680x4320", try_plan=try_plan)
    assert plan == Plan(packed=True, generate_first=True)
    assert warning and "before" in warning and "only just" in warning
    assert tried == [*((each, TRIAL_RESERVE) for each in plans(settings)), (plan, 0)]


def test_tight_memory_is_told_if_the_plan_changes_nothing() -> None:
    settings = Settings(quality="none", scale=1, fps="2x", fps_quality="high")
    plan, warning = choose_plan(settings, "7680x4320", try_plan=lambda _, reserve: "out of memory" if reserve else None)
    assert plan == Plan(packed=True) and warning and "only just" in warning


def test_other_problem_than_memory_is_told() -> None:
    with pytest.raises(ConversionError, match=r"^frame generation at 7680x4320 failed: the driver is too old$"):
        choose_plan(Settings(fps="2x"), "7680x4320", try_plan=lambda *_: "the driver is too old")

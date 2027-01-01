# ABOUTME: Finds a way to generate frames that fits in the free GPU memory, starting with the best result.
# ABOUTME: Tries a plan on the real video in another process, because a lack of memory can break CUDA for good.
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from vsr_converter.errors import ConversionError
from vsr_converter.settings import NO_VSR, Settings

# More than all effects together need for each output pixel (measured: up to 450 bytes at 4K).
ENOUGH_BYTES_PER_PIXEL = 600
# After this many source frames the encoder holds as many pictures as it ever does.
TRIAL_FRAMES = 12
TRIAL_SECONDS = 180
# The need for memory varies a little between runs, and other programs can take some during a conversion.
# The last trial does not keep this reserve.
TRIAL_RESERVE = 400 * 2**20


@dataclass(frozen=True)
class Plan:
    # Keep pictures as packed 10-bit values between the effects. They need a third of the memory.
    packed: bool = False
    # Replaces the setting. At 8K, "high" is slower than "medium" but needs much less memory.
    fps_quality: str | None = None
    # Generate frames before VSR, at the size of the source. VSR then has more frames to process.
    generate_first: bool = False


NORMAL_PLAN = Plan()


def is_memory_short(free_bytes: int, width: int, height: int) -> bool:
    return free_bytes < width * height * ENOUGH_BYTES_PER_PIXEL


def plans(settings: Settings) -> list[Plan]:
    result = [NORMAL_PLAN, Plan(packed=True)]
    if settings.fps_quality != "high":
        result.append(Plan(packed=True, fps_quality="high"))
    if settings.quality != NO_VSR and settings.scale > 1:
        result.append(Plan(packed=True, generate_first=True))
        if settings.fps_quality != "high":
            result.append(Plan(packed=True, fps_quality="high", generate_first=True))
    return result


def choose_plan(
    settings: Settings, size: str, *, try_plan: Callable[[Plan, int], str | None]
) -> tuple[Plan, str | None]:
    """Return the first plan that fits, with a warning if the user gets something else than expected.

    `try_plan` gets a plan and the number of bytes that must stay free. It returns the problem, or None.
    """
    candidates = plans(settings)
    for plan in candidates:
        if try_plan(plan, TRIAL_RESERVE) is None:
            return plan, _warning(plan, size)
    # The last plan needs the least memory. To refuse the video is worse than a conversion that can fail.
    plan = candidates[-1]
    problem = try_plan(plan, 0)
    if problem is None:
        tight = f"the free GPU memory is only just sufficient at {size}, so the conversion can fail"
        warning = _warning(plan, size)
        return plan, f"{warning}; {tight}" if warning else tight
    if "memory" in problem.lower():
        raise ConversionError(f"frame generation at {size} needs more GPU memory than is free: use a smaller --scale")
    raise ConversionError(f"frame generation at {size} failed: {problem}")


def _warning(plan: Plan, size: str) -> str | None:
    changes: list[str] = []
    if plan.generate_first:
        changes.append("frames are generated before VSR")
    if plan.fps_quality:
        changes.append(f"the fps quality '{plan.fps_quality}' is used")
    if not changes:
        return None
    problem = f"the free GPU memory is too small for the normal frame generation at {size}"
    return f"{problem}, so {' and '.join(changes)}, which can be slower"


def find_problem(source: Path, settings: Settings, plan: Plan, reserve: int) -> str | None:
    """Convert the first frames in another process and throw the result away. Return the error message, if any."""
    command = [sys.executable, "-m", "vsr_converter.memory", str(source.absolute())]
    values = [json.dumps(asdict(settings)), json.dumps(asdict(plan)), str(reserve)]
    try:
        # The CUDA libraries write long messages if the memory is not sufficient.
        result = subprocess.run([*command, *values], capture_output=True, text=True, timeout=TRIAL_SECONDS)
    except subprocess.TimeoutExpired:
        return f"a test with {TRIAL_FRAMES} frames took more than {TRIAL_SECONDS} seconds"
    if result.returncode == 0:
        return None
    lines = result.stderr.strip().splitlines()
    return lines[-1] if lines else f"a test with {TRIAL_FRAMES} frames stopped with exit code {result.returncode}"


def _trial() -> None:
    from vsr_converter.convert import convert_beginning

    source, settings, plan, reserve = sys.argv[1:]
    try:
        convert_beginning(
            Path(source), Settings(**json.loads(settings)), Plan(**json.loads(plan)), TRIAL_FRAMES, reserve=int(reserve)
        )
    except Exception as error:
        # find_problem reads the last line.
        sys.exit(str(error) or type(error).__name__)


if __name__ == "__main__":
    _trial()

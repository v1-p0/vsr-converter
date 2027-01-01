# ABOUTME: Integration tests for the plans that save GPU memory: their pictures must agree with the normal plan.
# ABOUTME: They convert a small clip with each plan on the real GPU.
import subprocess
from pathlib import Path

import pytest

from tests.conftest import MakeClip, frame_times
from vsr_converter.memory import NORMAL_PLAN, Plan
from vsr_converter.settings import Settings

pytestmark = pytest.mark.gpu


def psnr(first: Path, second: Path) -> float:
    command = ["ffmpeg", "-v", "info", "-i", str(first), "-i", str(second), "-lavfi", "psnr", "-f", "null", "-"]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stderr
    return float(output.split("average:")[1].split()[0])


@pytest.mark.parametrize("ten_bit", [False, True])
@pytest.mark.parametrize("hdr", [False, True])
@pytest.mark.parametrize(("plan", "least"), [(Plan(packed=True), 45), (Plan(packed=True, generate_first=True), 30)])
def test_plan_gives_nearly_the_same_pictures(
    plan: Plan, least: int, hdr: bool, ten_bit: bool, make_clip: MakeClip, tmp_path: Path
) -> None:
    from vsr_converter.convert import convert

    source = make_clip("clip.mkv", source="testsrc2=s=640x360:r=24:d=0.5")
    settings = Settings(fps="60", hdr=hdr, ten_bit=ten_bit, cq=10)
    normal, saving = tmp_path / "normal.mkv", tmp_path / "saving.mkv"
    convert(source, normal, settings, plan=NORMAL_PLAN)
    result = convert(source, saving, settings, plan=plan)
    assert (result.width, result.height, result.written) == (1280, 720, 30)
    assert frame_times(saving) == frame_times(normal)
    assert psnr(normal, saving) > least


def test_trial_in_its_own_process(make_clip: MakeClip) -> None:
    from vsr_converter.memory import find_problem

    source = make_clip("clip.mkv")
    assert find_problem(source, Settings(fps="2x"), Plan(packed=True), 2**20) is None
    problem = find_problem(source, Settings(fps="2x"), Plan(packed=True), 2**50)
    assert problem and "memory" in problem.lower() and "\n" not in problem
    # A picture that is too large for VSR stands for a plan that fails.
    huge = make_clip("huge.mkv", source="testsrc2=s=7680x4320:r=24:d=0.1")
    assert find_problem(huge, Settings(fps="2x", scale=4), NORMAL_PLAN, 2**20)


def test_trial_keeps_a_reserve_free(make_clip: MakeClip) -> None:
    import cupy as cp

    from vsr_converter.convert import convert_beginning

    source, settings = make_clip("clip.mkv"), Settings(fps="2x")
    convert_beginning(source, settings, NORMAL_PLAN, 3, reserve=2**20)
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        convert_beginning(source, settings, NORMAL_PLAN, 3, reserve=cp.cuda.Device().mem_info[1])

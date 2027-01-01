# ABOUTME: Command line of vsr-converter: "convert" for one video file and "batch" for a folder.
# ABOUTME: Results go to stdout. Progress, warnings and errors go to stderr.
import argparse
import sys
from collections import Counter
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from vsr_converter.batch import Job, Outcome, Status, plan_jobs, run_jobs
from vsr_converter.errors import ConversionError
from vsr_converter.output import check_paths
from vsr_converter.profiles import DEFAULT_PROFILE, load_profiles, make_settings, user_profiles_path
from vsr_converter.settings import (
    CHROMAS,
    CODECS,
    DEINTERLACE_MODES,
    ENCODERS,
    FPS_QUALITIES,
    QUALITIES,
    SCALES,
    Settings,
)

if TYPE_CHECKING:
    from vsr_converter.convert import Result


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"fast, balanced, quality, restore, hdr, or one from {user_profiles_path()} (default: {DEFAULT_PROFILE})",
    )
    common.add_argument("--quality", choices=QUALITIES, metavar="LEVEL", help=", ".join(QUALITIES))
    common.add_argument("--scale", type=int, choices=SCALES, help="1 only for denoise, deblur and none")
    common.add_argument("--codec", choices=CODECS, help="output codec (default: hevc)")
    common.add_argument(
        "--encoder", choices=ENCODERS, help="auto uses the CPU only if the GPU cannot do the job (default: auto)"
    )
    common.add_argument(
        "--chroma", choices=CHROMAS, help="colour resolution; many players support only 420 (default: 420)"
    )
    common.add_argument("--cq", type=int, help="encoder quality, 1 (best) to 51")
    common.add_argument(
        "--deinterlace",
        choices=DEINTERLACE_MODES,
        help="interlaced video: one picture from each field or from each frame (default: double)",
    )
    common.add_argument("--fps", help="generate frames: 2x to 8x, a rate such as 60 or 59.94, or source for none")
    common.add_argument("--fps-quality", choices=FPS_QUALITIES, help="quality of the generated frames")
    common.add_argument("--hdr", action=argparse.BooleanOptionalAction, help="convert SDR to HDR10 with TrueHDR")
    common.add_argument("--hdr-peak", type=int, metavar="NITS", help="brightest white, 400 to 2000")
    common.add_argument("--overwrite", action="store_true", help="replace existing outputs")

    parser = argparse.ArgumentParser(prog="vsr-converter", description="Convert video with NVIDIA RTX effects.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('vsr-converter')}")
    commands = parser.add_subparsers(dest="command", required=True)
    note = "Options for quality, size, codec, frame rate and HDR replace the value from the profile."
    convert = commands.add_parser("convert", parents=[common], help="convert one video file", epilog=note)
    convert.add_argument("input", type=Path, help="source video")
    convert.add_argument("output", type=Path, help="result; .mkv can hold every kind of stream")
    batch = commands.add_parser("batch", parents=[common], help="convert the videos in a folder", epilog=note)
    batch.add_argument("input", type=Path, help="source folder")
    batch.add_argument("output", type=Path, help="result folder; files that are already there are skipped")
    batch.add_argument("--recursive", action="store_true", help="include subfolders")
    batch.add_argument("--container", choices=("mkv", "mp4"), default="mkv", help="output type (default: mkv)")
    return parser.parse_args(argv)


class _Progress:
    """Shows one progress line on a terminal, and nothing when stderr goes to a file."""

    def __init__(self) -> None:
        self._active = sys.stderr.isatty()
        self._shown = False

    def show(self, done: int, total: int) -> None:
        if self._active:
            text = f"{done}/{total} ({done * 100 // total}%)" if total else str(done)
            print(f"\rframe {text}", end="", file=sys.stderr, flush=True)
            self._shown = True

    def clear(self) -> None:
        if self._shown:
            print("\r\x1b[K", end="", file=sys.stderr, flush=True)
            self._shown = False


def _describe(result: Result) -> str:
    speed = result.frames / result.seconds
    size = f"{result.width}x{result.height}"
    written = f", {result.written} written" if result.written != result.frames else ""
    return f"{size}, {result.frames} frames{written} in {result.seconds:.1f} s ({speed:.0f} fps)"


def _converter(settings: Settings, overwrite: bool, progress: _Progress) -> Callable[[Path, Path], str]:
    # This import loads the CUDA libraries, so help and option errors stay fast without it.
    try:
        from vsr_converter.convert import convert, start_cuda
    except (ImportError, OSError) as error:
        raise ConversionError(f"the NVIDIA libraries cannot load, check the NVIDIA driver: {error}") from error

    start_cuda()

    def run(source: Path, target: Path) -> str:
        try:
            result = convert(source, target, settings, overwrite=overwrite, progress=progress.show)
        finally:
            progress.clear()
        for warning in result.warnings:
            print(f"warning: {source.name}: {warning}", file=sys.stderr)
        return _describe(result)

    return run


def _run_batch(args: argparse.Namespace, settings: Settings, progress: _Progress) -> int:
    jobs = plan_jobs(args.input, args.output, recursive=args.recursive, container=args.container)
    convert = _converter(settings, args.overwrite, progress)

    def convert_job(job: Job) -> str:
        return convert(job.source, job.target)

    outcomes: list[Outcome] = []
    try:
        for outcome in run_jobs(jobs, convert_job, overwrite=args.overwrite):
            outcomes.append(outcome)
            name = outcome.job.source.relative_to(args.input)
            print(f"[{len(outcomes)}/{len(jobs)}] {outcome.status.value} {name}: {outcome.detail}", flush=True)
    finally:
        counts = Counter(outcome.status for outcome in outcomes)
        summary = ", ".join(f"{counts[status]} {status.value}" for status in Status)
        missing = len(jobs) - len(outcomes)
        print(summary + (f", {missing} not finished" if missing else ""))
    return 1 if counts[Status.FAILED] else 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    progress = _Progress()
    try:
        overrides = {
            name: getattr(args, name)
            for name in (
                "quality",
                "scale",
                "codec",
                "encoder",
                "chroma",
                "cq",
                "deinterlace",
                "fps",
                "fps_quality",
                "hdr",
                "hdr_peak",
            )
        }
        settings = make_settings(load_profiles(user_profiles_path()), args.profile, overrides)
        if args.command == "batch":
            return _run_batch(args, settings, progress)
        check_paths(args.input, args.output, overwrite=args.overwrite)
        print(f"{args.output}: {_converter(settings, args.overwrite, progress)(args.input, args.output)}")
        return 0
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

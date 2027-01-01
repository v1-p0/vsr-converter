# pyright: basic
# ABOUTME: Wraps NVIDIA Video Frame Generation: creates an image between two images in GPU memory.
# ABOUTME: At a scene cut it repeats the nearest image and does not mix the two scenes.
from fractions import Fraction
from typing import Any, Self

import cupy as cp
import nvvfx

from vsr_converter.errors import ConversionError
from vsr_converter.surfaces import to_floats, to_packed


class FrameGenerator:
    def __init__(self, width: int, height: int, packed: bool, quality: str) -> None:
        # The nvidia-vfx package has incomplete type information.
        effect_type: Any = nvvfx.VideoFrameGeneration
        self._packed = packed
        self._stream = cp.cuda.get_current_stream().ptr
        encoding = effect_type.ImageEncoding.RGB10A2 if self._packed else effect_type.ImageEncoding.RGB8
        self._effect = effect_type(
            device=0,
            mode=effect_type.Mode[quality.upper()],
            automatic_shot_change_detection_enabled=True,
            image_encoding=encoding,
        )
        self._effect.input_width, self._effect.input_height = width, height
        try:
            self._effect.load(stream_ptr=self._stream)
        except Exception as error:
            self._effect.close()
            raise ConversionError(
                f"NVIDIA frame generation cannot start at {width}x{height}. It needs an RTX 40 or newer: {error}"
            ) from error

    def run(self, previous: cp.ndarray, current: cp.ndarray, position: Fraction) -> cp.ndarray:
        convert = to_packed if self._packed else to_floats
        images = convert(previous), convert(current)
        output = self._effect.run_at_timestep(*images, float(position), stream_ptr=self._stream, non_blocking=True)
        # The effect owns this memory and overwrites it in the next run.
        return cp.from_dlpack(output).copy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        cp.cuda.get_current_stream().synchronize()
        self._effect.close()

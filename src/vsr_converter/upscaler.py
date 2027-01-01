# pyright: basic
# ABOUTME: Wraps NVIDIA Video Super Resolution: takes and returns RGB images in GPU memory.
# ABOUTME: Uses packed 10-bit images for 10-bit video, so no precision is lost, and to save memory.
from typing import Any, Self

import cupy as cp
import nvvfx

from vsr_converter.errors import ConversionError
from vsr_converter.settings import Settings
from vsr_converter.surfaces import to_floats, to_packed


class Upscaler:
    def __init__(self, width: int, height: int, packed: bool, settings: Settings) -> None:
        # The nvidia-vfx package has incomplete type information.
        effect_type: Any = nvvfx.VideoSuperRes
        self._packed = packed
        self._stream = cp.cuda.get_current_stream().ptr
        encoding = effect_type.ImageEncoding.RGB10A2 if self._packed else effect_type.ImageEncoding.RGB8
        level = effect_type.QualityLevel[settings.quality.upper().replace("-", "_")]
        self._effect = effect_type(device=0, quality=level, image_encoding=encoding)
        self._effect.input_width, self._effect.input_height = width, height
        self._effect.output_width, self._effect.output_height = width * settings.scale, height * settings.scale
        try:
            self._effect.load(stream_ptr=self._stream)
        except Exception as error:
            self._effect.close()
            raise ConversionError(f"NVIDIA VSR cannot process {width}x{height} at this scale: {error}") from error

    def run(self, image: cp.ndarray) -> cp.ndarray:
        image = to_packed(image) if self._packed else to_floats(image)
        output = self._effect.run(image, stream_ptr=self._stream, non_blocking=True)
        # The effect owns this memory and overwrites it in the next run.
        return cp.from_dlpack(output).copy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        cp.cuda.get_current_stream().synchronize()
        self._effect.close()

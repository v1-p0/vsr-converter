# pyright: basic
# ABOUTME: Wraps NVIDIA TrueHDR: turns SDR images in GPU memory into HDR10 images.
# ABOUTME: The result has BT.2020 colours and the PQ brightness curve.
from typing import Any, Self

import cupy as cp
import nvvfx

from vsr_converter.errors import ConversionError
from vsr_converter.settings import Settings
from vsr_converter.surfaces import to_packed


class HdrConverter:
    def __init__(self, settings: Settings) -> None:
        # The nvidia-vfx package has incomplete type information.
        effect_type: Any = nvvfx.TrueHDR
        self._stream = cp.cuda.get_current_stream().ptr
        self._effect = effect_type(
            device=0,
            input_encoding=effect_type.ImageEncoding.RGB10A2,
            luminance=settings.hdr_peak,
            contrast=settings.hdr_contrast,
            saturation=settings.hdr_saturation,
            middle_gray=settings.hdr_middle_gray,
        )
        try:
            self._effect.load(stream_ptr=self._stream)
        except Exception as error:
            self._effect.close()
            raise ConversionError(f"NVIDIA TrueHDR cannot start: {error}") from error

    def run(self, image: cp.ndarray) -> cp.ndarray:
        output = self._effect.run(to_packed(image), stream_ptr=self._stream, non_blocking=True)
        # The effect owns this memory and overwrites it in the next run.
        return cp.from_dlpack(output).copy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        cp.cuda.get_current_stream().synchronize()
        self._effect.close()

# ABOUTME: Integration test of the parts of the CUDA toolkit that CuPy needs to compile the kernels of the tool.
# ABOUTME: They must come with the dependencies, because most computers do not have the toolkit. Needs no GPU.
import sys
from pathlib import Path

from cuda.pathfinder import find_nvidia_header_directory, load_nvidia_dynamic_lib


def test_the_compiler_comes_with_the_dependencies() -> None:
    library = load_nvidia_dynamic_lib("nvrtc").abs_path
    assert library is not None
    assert Path(library).is_relative_to(sys.prefix)


def test_the_headers_come_with_the_dependencies() -> None:
    headers = find_nvidia_header_directory("cudart")
    assert headers is not None
    assert Path(headers).is_relative_to(sys.prefix)
    assert (Path(headers) / "cuda_runtime.h").is_file()

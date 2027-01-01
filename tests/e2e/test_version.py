# ABOUTME: End-to-end test of the --version option. The install tests of the release run the same option.
# ABOUTME: This test needs no GPU.
import tomllib
from pathlib import Path

from tests.conftest import run_command

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_version_is_the_version_of_the_package() -> None:
    version = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    result = run_command("--version")
    assert (result.returncode, result.stdout, result.stderr) == (0, f"vsr-converter {version}\n", "")

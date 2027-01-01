# ABOUTME: Loads quality profiles from the built-in TOML file and the user's own file.
# ABOUTME: Combines a profile with command line options into validated settings.
import os
import tomllib
from collections.abc import Mapping
from dataclasses import fields
from importlib import resources
from pathlib import Path
from typing import Any

from vsr_converter.errors import ConversionError
from vsr_converter.settings import Settings

DEFAULT_PROFILE = "balanced"

Profiles = dict[str, dict[str, Any]]


def user_profiles_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ".config") / "vsr-converter/profiles.toml"


def load_profiles(user_file: Path) -> Profiles:
    """Return the built-in profiles, changed and extended by the user's file if it exists."""
    built_in = resources.files("vsr_converter").joinpath("profiles.toml").read_text(encoding="utf-8")
    profiles = _parse(built_in, "built-in profiles")
    if user_file.is_file():
        for name, values in _parse(user_file.read_text(encoding="utf-8"), str(user_file)).items():
            profiles[name] = profiles.get(name, {}) | values
    return profiles


def _parse(text: str, origin: str) -> Profiles:
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConversionError(f"{origin}: {error}") from error
    types = {field.name: type(field.default) for field in fields(Settings)}
    for name, values in document.items():
        if not isinstance(values, dict):
            raise ConversionError(f"{origin}: '{name}' must be a table: [{name}]")
        for key, value in values.items():
            if key not in types:
                raise ConversionError(f"{origin}: unknown key '{key}' in [{name}] (known: {', '.join(types)})")
            # An exact comparison, because in Python a bool is also an int.
            if type(value) is not types[key]:
                raise ConversionError(f"{origin}: '{key}' in [{name}] must be of type {types[key].__name__}")
    return document


def make_settings(profiles: Profiles, name: str, overrides: Mapping[str, Any]) -> Settings:
    """Combine a profile with the options that are not None."""
    if name not in profiles:
        raise ConversionError(f"unknown profile '{name}' (known: {', '.join(profiles)})")
    return Settings(**profiles[name] | {key: value for key, value in overrides.items() if value is not None})

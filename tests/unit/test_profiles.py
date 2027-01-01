# ABOUTME: Unit tests for quality profiles: built-in values, the user's file and command line overrides.
# ABOUTME: These tests need no GPU.
from pathlib import Path

import pytest

from vsr_converter.errors import ConversionError
from vsr_converter.profiles import load_profiles, make_settings, user_profiles_path
from vsr_converter.settings import Settings


def test_every_built_in_profile_is_valid(tmp_path: Path) -> None:
    profiles = load_profiles(tmp_path / "missing.toml")
    assert list(profiles) == ["fast", "balanced", "quality", "restore", "hdr"]
    settings = {name: make_settings(profiles, name, {}) for name in profiles}
    assert settings["balanced"] == Settings()
    assert settings["fast"].cq > settings["balanced"].cq > settings["quality"].cq
    assert settings["restore"].scale == 1
    assert [name for name, values in settings.items() if values.hdr] == ["hdr"]


def test_options_override_the_profile(tmp_path: Path) -> None:
    profiles = load_profiles(tmp_path / "missing.toml")
    settings = make_settings(profiles, "quality", {"cq": 25, "scale": None})
    assert (settings.cq, settings.scale, settings.quality) == (25, 2, "ultra")


def test_overrides_are_checked_together_with_the_profile(tmp_path: Path) -> None:
    profiles = load_profiles(tmp_path / "missing.toml")
    with pytest.raises(ConversionError, match="--scale 1"):
        make_settings(profiles, "restore", {"scale": 2})
    assert make_settings(profiles, "restore", {"scale": 2, "quality": "high"}).scale == 2


def test_user_file_changes_and_adds_profiles(tmp_path: Path) -> None:
    path = tmp_path / "profiles.toml"
    path.write_text('[quality]\ncq = 12\n\n[anime]\nquality = "highbitrate-ultra"\nscale = 3\n')
    profiles = load_profiles(path)
    quality, anime = make_settings(profiles, "quality", {}), make_settings(profiles, "anime", {})
    assert (quality.cq, quality.quality) == (12, "ultra")
    assert (anime.quality, anime.scale, anime.cq) == ("highbitrate-ultra", 3, Settings().cq)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[fast\n", "profiles.toml"),
        ("fast = 1\n", "fast"),
        ("[fast]\nspeed = 3\n", "speed"),
        ('[fast]\ncq = "low"\n', "cq"),
        ("[fast]\ncq = true\n", "cq"),
        ("[fast]\nten_bit = 1\n", "ten_bit"),
    ],
)
def test_mistakes_in_the_user_file_are_explained(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "profiles.toml"
    path.write_text(text)
    with pytest.raises(ConversionError, match=message):
        load_profiles(path)


def test_unknown_profile_lists_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ConversionError, match="fast, balanced, quality, restore, hdr"):
        make_settings(load_profiles(tmp_path / "missing.toml"), "best", {})


def test_user_file_follows_the_xdg_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", "/xdg")
    assert user_profiles_path() == Path("/xdg/vsr-converter/profiles.toml")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert user_profiles_path() == Path.home() / ".config/vsr-converter/profiles.toml"

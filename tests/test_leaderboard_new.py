"""leaderboard.py new: the tergite-chipcal release an entry declares, which the check on a pull request installs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import leaderboard  # noqa: E402


def test_a_new_entry_declares_the_installed_release(monkeypatch):
    monkeypatch.setattr(leaderboard.metadata, "version", lambda name: {"tergite-chipcal": "9.8.7"}[name])
    assert leaderboard.installed_version() == "9.8.7"


def test_without_an_installed_distribution_it_declares_the_checkout_version(monkeypatch):
    tomllib = pytest.importorskip("tomllib")

    def missing(name):
        raise leaderboard.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(leaderboard.metadata, "version", missing)
    pyproject = tomllib.loads((leaderboard.ROOT / "pyproject.toml").read_text())
    assert leaderboard.installed_version() == pyproject["project"]["version"]

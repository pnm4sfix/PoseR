"""Fixtures for the end-to-end tests, which use PoseR the way a person does."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from poser._panels import _factories
from poser.core import session
from poser.core.settings import settings

_RECORDING = Path(__file__).parents[2] / "data" / "PoseRTestData"
_PANEL_CACHES = (
    "_data_cache",
    "_analysis_cache",
    "_annotation_cache",
    "_ethogram_cache",
    "_inference_cache",
    "_metrics_cache",
    "_identity_cache",
)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    """The folder generated files go to, so none lands in the repository."""
    folder = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", folder)
    return folder


@pytest.fixture
def recording() -> Path:
    """The folder of the published test recording; skips the test without it."""
    if not _RECORDING.is_dir():
        pytest.skip("data/PoseRTestData is missing; see the tests workflow")
    return _RECORDING


@pytest.fixture
def run_poser(tmp_path, data_dir):
    """Run a poser command as in a terminal, starting in tmp_path."""

    def run(*arguments, cwd: Path = tmp_path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "poser.cli.main", *map(str, arguments)],
            cwd=cwd,
            env={**os.environ, "POSER_DATA_DIR": str(data_dir), "PYTHONUTF8": "1"},
            capture_output=True,
            encoding="utf-8",
            timeout=600,
        )

    return run


@pytest.fixture
def viewer(make_napari_viewer, monkeypatch):
    """A hidden napari window that no panel of an earlier test is wired to."""
    for cache in _PANEL_CACHES:
        monkeypatch.setattr(_factories, cache, {})
    monkeypatch.setattr(_factories, "_wired", set())
    monkeypatch.setattr(session, "_SESSION_REGISTRY", {})
    # It would keep a log file open that Windows then refuses to delete.
    monkeypatch.setattr(_factories, "_configure_logging", lambda: None)
    return make_napari_viewer()


@pytest.fixture
def open_panel(viewer):
    """Open a PoseR panel as the Plugins menu does, for example open_panel("data")."""

    def open_(name: str):
        panel = getattr(_factories, f"make_{name}_panel")()
        viewer.window.add_dock_widget(panel, name=f"PoseR — {name.title()}")
        return panel

    return open_

"""Fixtures for all tests."""

from __future__ import annotations

import faulthandler
import os
import tempfile
from pathlib import Path

import pytest
from qtpy.QtWidgets import QMessageBox


@pytest.fixture(autouse=True)
def no_unexpected_message_box(monkeypatch) -> None:
    """Let a message box that a test does not expect fail the test.

    Nobody is there to click it away, so on GitHub a test would wait for hours.
    """

    def fail(_parent, title: str, text: str, *_buttons) -> None:
        raise AssertionError(f"Unexpected message box: {title}: {text}")

    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, fail)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol():
    """End a process in which one test takes ten minutes, and note where it is.

    This works even when a call into the system does not come back to Python.
    """
    with open(_place_of_note(os.environ.get("PYTEST_XDIST_WORKER")), "w") as note:
        faulthandler.dump_traceback_later(600, exit=True, file=note)
        try:
            return (yield)
        finally:
            faulthandler.cancel_dump_traceback_later()


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(report) -> None:
    """Show a stuck test, and where it was, like any other failed test on GitHub."""
    report.when = "call"
    report.longrepr += "\n" + _place_of_note(report.node.gateway.id).read_text()


def _place_of_note(process: str | None) -> Path:
    return Path(tempfile.gettempdir()) / f"poser-tests-{process}.txt"

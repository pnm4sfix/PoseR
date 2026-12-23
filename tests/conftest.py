"""Fixtures for all tests."""

from __future__ import annotations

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


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(report) -> None:
    """Show a test that ran into the time limit like any other failed test on GitHub."""
    report.when = "call"

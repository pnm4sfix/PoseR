"""Run the long steps of the Identity panel in the background, one at a time."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from typing import Any

from napari.qt.threading import GeneratorWorker, thread_worker
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

from poser.core.exceptions import IdentityError, PoseRError
from poser.core.schemas.identity import IdentityProgress

log = logging.getLogger(__name__)

Job = Generator[IdentityProgress, None, Any]


class JobRunner(QWidget):
    """A progress bar and a line of text, for one job in the background."""

    busy_changed = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._worker: GeneratorWorker | None = None  # the job running now, if any
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # Both keep their place, so that the buttons below never move.
        self._progress = QProgressBar()
        policy = self._progress.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._progress.setSizePolicy(policy)
        self._progress.hide()
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setAlignment(Qt.AlignTop)
        # Room for three lines: with the margins of napari they are as high as four.
        self._status.setMinimumHeight(4 * self._status.fontMetrics().lineSpacing())
        layout.addWidget(self._progress)
        layout.addWidget(self._status)

    @property
    def is_busy(self) -> bool:
        """Whether a job is running."""
        return self._worker is not None

    def say(self, text: str) -> None:
        """Show a line of text."""
        self._status.setText(text)

    def run(self, job: Job, on_done: Callable[[Any], None]) -> None:
        """Start a job.

        Args:
            job: Yields its progress and returns its result. It runs in another thread,
                so it must not touch widgets or layers.
            on_done: Called in the UI thread with the result, if the job succeeds.
        """
        # Errors are shown here, so napari need not show them a second time.
        worker = thread_worker(_raise_every_error, ignore_errors=True)(job)
        worker.yielded.connect(self._on_yielded)
        worker.returned.connect(on_done)
        worker.errored.connect(self._on_errored)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self._progress.show()
        self.busy_changed.emit(True)
        worker.start()

    def _on_yielded(self, progress: IdentityProgress) -> None:
        self.say(f"{progress.step} …")
        # A range of 0 to 0 makes the bar show a moving "busy" pattern.
        self._progress.setRange(0, 100 if progress.share else 0)
        self._progress.setValue(int(100 * progress.share))

    def _on_errored(self, exc: Exception) -> None:
        if isinstance(exc, IdentityError):  # the person can repair it
            log.warning("The job stopped: %s", exc)
        else:
            log.error("The job failed", exc_info=exc)
        self.say(str(exc))

    def _on_finished(self) -> None:
        self._worker = None
        self._progress.hide()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self.busy_changed.emit(False)


def _raise_every_error(job: Job) -> Job:
    """Run a job so that no error is lost.

    napari reports no RuntimeError of a generator, not even that the job has ended, and
    that is what torch raises when the memory is full.
    """
    try:
        return (yield from job)
    except RuntimeError as exc:
        raise PoseRError(f"The computer could not finish this step: {exc}") from exc

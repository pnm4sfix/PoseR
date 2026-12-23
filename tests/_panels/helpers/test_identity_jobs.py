"""Tests for poser._panels.helpers.identity_jobs."""

from __future__ import annotations

import pytest

from poser._panels.helpers.identity_jobs import JobRunner
from poser.core.exceptions import IdentityError
from poser.core.schemas.identity import IdentityProgress


@pytest.fixture
def runner(qtbot) -> JobRunner:
    runner = JobRunner()
    qtbot.addWidget(runner)
    return runner


def _wait_for_the_end(runner, qtbot) -> None:
    qtbot.waitUntil(lambda: not runner.is_busy, timeout=5000)


def test_the_result_of_a_job_is_handed_over(runner, qtbot):
    def job():
        yield IdentityProgress("Counting", 0.5)
        return 42

    results, busy = [], []
    runner.busy_changed.connect(busy.append)

    runner.run(job(), results.append)
    _wait_for_the_end(runner, qtbot)

    assert results == [42]
    assert busy == [True, False]
    assert runner._status.text() == "Counting …"


def test_the_bar_is_there_only_while_a_job_runs(runner, qtbot):
    # After a finished training it stood at 0%, as if nothing had happened.
    def job():
        yield IdentityProgress("Counting", 0.5)

    assert runner._progress.isHidden()

    runner.run(job(), lambda _result: None)
    assert not runner._progress.isHidden()
    _wait_for_the_end(runner, qtbot)

    assert runner._progress.isHidden()


@pytest.mark.parametrize("error", [IdentityError, RuntimeError, ValueError])
def test_every_error_is_shown_and_ends_the_job(runner, qtbot, error):
    # napari reports no RuntimeError of a generator, so the buttons stayed grey.
    def job():
        yield IdentityProgress("Counting", 0)
        raise error("there is no memory left")

    results = []

    runner.run(job(), results.append)
    _wait_for_the_end(runner, qtbot)

    assert results == []
    assert "there is no memory left" in runner._status.text()

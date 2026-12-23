"""Tests for the packages that setup.cfg declares."""

from __future__ import annotations

import sys
from configparser import ConfigParser
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement
from ultralytics.utils import checks


def test_the_package_that_tracking_needs_is_declared(monkeypatch):
    # Without lap, ultralytics asks pip for it in the middle of a job.
    asked = []
    monkeypatch.setattr(checks, "check_requirements", asked.append)
    monkeypatch.setitem(sys.modules, "lap", None)
    matching = "ultralytics.trackers.utils.matching"
    monkeypatch.delitem(sys.modules, matching, raising=False)
    with pytest.raises(ImportError):  # older versions import lap with the module
        import_module(matching).linear_assignment(np.zeros((1, 1)), thresh=1)
    setup = ConfigParser()
    setup.read(Path(__file__).parents[1] / "setup.cfg", encoding="utf-8")
    lines = setup["options"]["install_requires"].splitlines()

    declared = {Requirement(line).name for line in lines if line.strip()}

    assert {Requirement(package).name for package in asked} == {"lap"}
    assert "lap" in declared

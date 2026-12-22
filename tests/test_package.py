"""Tests for the names that the poser package offers."""

from __future__ import annotations

import subprocess
import sys

import pytest

import poser


@pytest.mark.parametrize("name", poser.__all__)
def test_every_public_name_can_be_imported(name):
    assert getattr(poser, name).__name__ == name


def test_the_modules_are_reached_through_the_package():
    # A notebook may say `import poser` and then poser.core.io.read_coords(...).
    code = "import poser; poser.core.io.read_coords; poser.training.trainer; poser.api"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_tab_completion_offers_every_public_name_and_module():
    assert {*poser.__all__, "api", "core", "training"} <= set(dir(poser))


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        poser.no_such_name

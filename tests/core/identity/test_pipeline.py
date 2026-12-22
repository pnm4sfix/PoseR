"""Tests for poser.core.identity.pipeline."""

from __future__ import annotations

import pytest

from poser.core.exceptions import IdentityError
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import Masks
from poser.core.settings import settings

from ...conftest import FRAME_STEP, QUICK

ANIMALS = ["A1", "A2", "A3"]


@pytest.fixture(autouse=True)
def use_the_processor(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


@pytest.fixture
def pipeline(cage) -> IdentityPipeline:
    """A recording in which all animals hide for a while, so there are 6 pieces."""
    masks = cage.masks.copy()
    masks[18:22] = 0
    recording = Recording(Masks(masks), cage.video_path, frames_per_moment=FRAME_STEP)
    return IdentityPipeline(recording, QUICK)


def test_every_animal_is_named_from_one_example_each(pipeline):
    steps = list(pipeline.iter_training(ANIMALS, {0: 0, 1: 1, 5: 2}, nests=[]))

    assert pipeline.names.name.tolist() == [0, 1, 2, 0, 1, 2]
    assert pipeline.names.confidence[[0, 1, 5]].tolist() == [1, 1, 1]
    names = list(dict.fromkeys(progress.step for progress in steps))
    assert names == [
        "Cutting the animals out of the video",
        "Finding the heads",
        "Learning to tell the animals apart",
        "Learning the names",
        "Joining the pieces to one path per animal",
    ]

    # More examples only need the last two steps.
    steps = pipeline.iter_training(ANIMALS, {0: 0, 1: 1, 2: 2, 3: 0}, nests=[])
    assert next(steps).step == "Learning the names"


def test_mistakes_are_found_before_the_training(pipeline):
    given = {0: 0, 1: 1}

    with pytest.raises(IdentityError, match="Frame 0 shows 3 animals, but the list"):
        next(pipeline.iter_training(["A1", "A2"], given, nests=[]))
    with pytest.raises(IdentityError, match="no example of A3 yet"):
        next(pipeline.iter_training(ANIMALS, given, nests=[]))

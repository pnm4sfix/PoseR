"""Tests for poser.core.identity.project."""

from __future__ import annotations

import json

import numpy as np
import pytest

from poser.core.exceptions import IdentityError
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import Masks, PieceNames

from ...conftest import FRAME_STEP


@pytest.fixture
def project(cage) -> IdentityProject:
    """Three animals that all hide for a while: pieces 0 to 2, and 3 to 5 after it."""
    masks = cage.masks.copy()
    masks[18:22] = 0
    recording = Recording(Masks(masks), cage.video_path, frames_per_moment=FRAME_STEP)
    return IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])


def _find_names(project, name: list[int], confidence: list[float] | float) -> None:
    """Pretend that the software was trained and found these names."""
    names = PieceNames(np.array(name), np.zeros(6) + confidence)
    project.pipeline.names = names
    project.set_animals(project.animals)


def test_a_piece_keeps_the_last_name_it_got(project):
    project.give(0, 1)
    project.give(0, 2)
    project.give(3, 2)

    assert [project.describe(piece) for piece in range(4)] == ["A3", "", "", "A3"]
    assert project.count_examples() == [0, 0, 36]

    project.take_back(0)
    project.take_back(1)  # it has no name, which is fine
    assert project.examples == {3: 2}


def test_one_animal_cannot_be_in_two_places(project):
    project.give(3, 0)

    with pytest.raises(
        IdentityError, match="A1 is already another animal in frame 176"
    ):
        project.give(4, 0)

    assert project.examples == {3: 0}


def test_the_name_of_a_person_wins_over_the_software(project):
    _find_names(project, [0, 1, 2, 0, 1, 2], 0.75)
    assert project.describe(4) == "A2 0.75"

    project.give(4, 2)

    assert project.describe(4) == "A3"
    # Piece 5 is seen at the same time, so it cannot be A3 as well.
    assert project.names.name.tolist() == [0, 1, 2, 0, 2, -1]

    project.take_back(4)
    assert project.names.name.tolist() == [0, 1, 2, 0, 1, 2]


def test_the_pieces_of_a_removed_animal_lose_their_name(project):
    _find_names(project, [0, 1, 2, 0, 1, 2], 0.75)
    project.give(1, 2)
    project.give(3, 0)

    project.set_animals(["A1", "A2"])

    assert project.examples == {3: 0}
    assert project.names.name.tolist() == [0, 1, -1, 0, 1, -1]
    assert project.names.confidence.tolist() == [0.75, 0.75, 0, 1, 0.75, 0]


def test_the_longest_pieces_are_named_first(cage):
    masks = cage.masks.copy()
    masks[10:][masks[10:] == 1] = 0  # the first animal hides after 10 moments
    masks[30:][masks[30:] == 2] = 0
    recording = Recording(Masks(masks), cage.video_path, frames_per_moment=FRAME_STEP)
    project = IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])

    assert project.length.tolist() == [10, 30, 40]
    assert project.end_frame.tolist() == [72, 232, 312]
    assert project.list_doubtful().tolist() == [2, 1, 0]


def test_pieces_with_the_most_wrong_pictures_are_checked_first(project):
    _find_names(project, [0, 1, 2, 0, 1, 2], [0.5, 0.9, 1.0, 0.1, 0.99, 0.6])

    # Pieces 2 and 4 are left out: they hardly have a wrong picture.
    assert project.list_doubtful().tolist() == [3, 0, 5, 1]

    project.give(3, 0)
    assert project.list_doubtful().tolist() == [0, 5, 1]


def test_what_a_person_did_survives_saving(project):
    # The panel takes numbers from arrays, and json cannot save a numpy number.
    project.give(np.int64(1), np.int64(0))
    project.give(5, 2)
    project.nests = [np.array([[0, 0], [30, 0], [30, 40]])]
    text = json.dumps(project.to_dict())

    later = IdentityProject(project.pipeline, ["animal1", "animal2"])
    assert later.restore(json.loads(text)) == 0

    assert later.animals == ["A1", "A2", "A3"]
    assert later.examples == {1: 0, 5: 2}
    np.testing.assert_array_equal(later.nests[0], project.nests[0])


def test_saved_examples_that_do_not_fit_any_more_are_left_out(project):
    places = [
        {"frame": 0, "x": 0.0, "y": 0.0, "animal": 1},  # beside all animals
        {"frame": 10**6, "x": 38.0, "y": 34.0, "animal": 1},  # after the video
    ]

    lost = project.restore({"animals": ["A1", "A2"], "nests": [], "examples": places})

    assert lost == 2
    assert project.examples == {}

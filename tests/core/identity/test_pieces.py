"""Tests for poser.core.identity.pieces."""

from __future__ import annotations

import numpy as np
import pytest

from poser.core.identity.pieces import PieceTracker
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks

from ...conftest import HEIGHT, MOMENTS, WIDTH


def _track(cage, places: dict[int, list[tuple]], ratio: float = 1.5) -> list:
    """Follow animals of 10 x 20 pixels, given the left top corner of each.

    A third number is another width.
    """
    masks = np.zeros((MOMENTS, HEIGHT, WIDTH), np.uint8)
    for moment, corners in places.items():
        for number, (x, y, *width) in enumerate(corners, start=1):
            masks[moment, y : y + 10, x : x + (width or [20])[0]] = number
    recording = Recording(Masks(masks), cage.video_path, IdentityConfig())
    return PieceTracker(IdentityConfig(), recording).track(ratio).tolist()


def test_animals_in_their_own_lanes_are_followed_to_the_end(cage):
    recording = Recording(Masks(cage.masks), cage.video_path, IdentityConfig())

    piece = PieceTracker(IdentityConfig(), recording).track(doubt_ratio=1.5)

    assert piece.tolist() == [0, 1, 2] * MOMENTS


def test_a_jump_starts_a_new_piece(cage):
    assert _track(cage, {0: [(10, 10)], 1: [(20, 10)], 2: [(90, 10)]}) == [0, 0, 1]


def test_a_gap_starts_a_new_piece(cage):
    assert _track(cage, {0: [(10, 10)], 2: [(10, 10)]}) == [0, 1]


def test_animals_that_touch_start_new_pieces(cage):
    apart, touching = [(10, 10), (60, 10)], [(30, 10), (50, 10)]

    assert _track(cage, {0: apart, 1: touching, 2: apart}) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(("gap", "expected"), [(0, [0, 1, 2, 3]), (6, [0, 1, 0, 1])])
def test_animals_touch_before_their_outlines_overlap(cage, gap, expected):
    places = {0: [(30, 10), (50 + gap, 10)], 1: [(30, 16), (50 + gap, 16)]}

    assert _track(cage, places) == expected


def test_animals_that_rest_side_by_side_are_followed(cage):
    # In a crowded pen nearly every picture was a piece of its own.
    places = {0: [(30, 10), (50, 10)], 1: [(31, 10), (51, 11)], 2: [(30, 10), (50, 10)]}

    assert _track(cage, places) == [0, 1, 0, 1, 0, 1]


def test_two_outlines_that_merge_leave_doubt(cage):
    # The large one hardly changes, but now it also covers its neighbour.
    places = {0: [(30, 10, 30), (60, 10, 10)], 1: [(30, 10, 40)]}

    assert _track(cage, places) == [0, 1, 2]


def test_a_scrap_that_disappears_in_a_large_outline_leaves_no_doubt(cage):
    places = {0: [(30, 10, 55), (85, 10, 5)], 1: [(30, 10, 60)]}

    assert _track(cage, places) == [0, 1, 0]


def test_an_outline_that_falls_into_two_leaves_doubt(cage):
    places = {0: [(30, 10, 40)], 1: [(30, 10, 30), (60, 10, 10)]}

    assert _track(cage, places) == [0, 1, 2]


def test_a_dot_in_the_middle_of_a_resting_animal_does_not_replace_it(cage):
    # Its middle is nearer than the middle of the animal itself, which moved a little.
    masks = np.zeros((MOMENTS, HEIGHT, WIDTH), np.uint8)
    masks[0, 10:30, 50:90] = 1
    masks[1, 10:30, 56:96] = 1
    masks[1, 15:25, 64:76] = 0
    masks[1, 19:21, 68:72] = 2
    recording = Recording(Masks(masks), cage.video_path, IdentityConfig())

    piece = PieceTracker(IdentityConfig(), recording).track(doubt_ratio=1.5)

    assert piece.tolist() == [0, 0, 1]


def test_a_match_that_is_not_the_nearest_one_leaves_doubt(cage):
    # The first one walks, the second one hides, and a third one comes out below. The
    # first and the third were linked, and the second and the first.
    places = {0: [(50, 40), (50, 26)], 1: [(58, 40), (50, 54)]}

    assert _track(cage, places) == [0, 1, 2, 3]


def test_two_candidates_at_almost_the_same_distance_leave_doubt(cage):
    # The animal of the first moment can be either of the two of the second one.
    places = {0: [(50, 40)], 1: [(50, 28), (50, 54)]}

    assert _track(cage, places) == [0, 1, 2]


@pytest.mark.parametrize(("ratio", "expected"), [(1.5, [0, 0, 1]), (3.0, [0, 1, 2])])
def test_a_larger_ratio_is_stricter(cage, ratio, expected):
    places = {0: [(50, 40)], 1: [(50, 34), (50, 56)]}

    assert _track(cage, places, ratio) == expected

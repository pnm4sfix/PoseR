"""Tests for poser.core.identity.paths."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from poser.core.exceptions import IdentityError
from poser.core.identity.paths import PathBuilder
from poser.core.schemas.identity import IdentityConfig, PieceNames

LEFT_NEST = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
RIGHT_NEST = LEFT_NEST + [20, 0]
UNDECIDED = [0.5, 0.5]


def _build(
    pieces: list[tuple[int, int, float, float]],
    chances: list[list[float]],
    given: dict[int, int] | None = None,
    nests: tuple[np.ndarray, ...] = (),
    config: IdentityConfig | None = None,
) -> PieceNames:
    """Find the paths through animals that stand still.

    Args:
        pieces: First moment, last moment, x and y of each piece. A body length is 1.
        chances: The chance of each name for each piece.
    """
    moment, center, piece, chance_of_picture = [], [], [], []
    for number, (first, last, x, y) in enumerate(pieces):
        for time in range(first, last + 1):
            moment.append(time)
            center.append((x, y))
            piece.append(number)
            chance_of_picture.append(chances[number])
    order = np.argsort(moment, kind="stable")
    recording = SimpleNamespace(
        moment=np.array(moment)[order],
        center=np.array(center, float)[order],
        body_length=1.0,
    )
    builder = PathBuilder(
        config or IdentityConfig(), recording, np.array(piece)[order], list(nests)
    )
    return builder.build(np.array(chance_of_picture, float)[order], given or {})


def test_a_blurry_piece_gets_its_name_from_the_pieces_around_it():
    # The second piece looks a little like the other animal, but nobody can jump.
    pieces = [(0, 9, 0, 0), (10, 12, 0, 0), (13, 20, 0, 0), (0, 20, 9, 9)]
    chances = [[0.9, 0.1], [0.4, 0.6], [0.9, 0.1], [0.2, 0.8]]

    names = _build(pieces, chances)

    assert names.name.tolist() == [0, 0, 0, 1]
    assert names.confidence[1] == pytest.approx(0.4)


def test_the_closer_piece_goes_on():
    # Both later pieces look a little like the other animal.
    pieces = [(0, 9, 0, 0), (0, 9, 1.2, 0), (10, 19, 0, 0), (10, 19, 1.2, 0)]
    chances = [[0.9, 0.1], [0.1, 0.9], [0.45, 0.55], [0.55, 0.45]]

    assert _build(pieces, chances).name.tolist() == [0, 1, 0, 1]


def test_an_animal_that_is_lost_for_a_moment_cannot_get_far():
    # 6 moments later one piece is near, the other 5 body lengths away.
    pieces = [(0, 9, 0, 0), (0, 30, 9, 9), (16, 30, 1, 0), (40, 49, 5, 0)]
    chances = [[0.9, 0.1], [0.1, 0.9], UNDECIDED, UNDECIDED]

    names = _build(pieces, chances)

    assert names.name[:3].tolist() == [0, 1, 0]


def test_an_animal_comes_out_of_the_nest_it_went_into():
    pieces = [(0, 5, 1, 1), (0, 5, 21, 1), (90, 95, 1, 1), (90, 95, 21, 1)]
    chances = [[0.9, 0.1], [0.1, 0.9], UNDECIDED, UNDECIDED]

    names = _build(pieces, chances, nests=(LEFT_NEST, RIGHT_NEST))

    assert names.name.tolist() == [0, 1, 0, 1]


def test_one_animal_goes_into_a_nest_while_another_comes_out():
    # The second piece starts where the first one ends, as if it went on. That made the
    # truth impossible, so the third piece got a name that it did not look like.
    pieces = [(0, 9, 1, 1), (10, 19, 1.3, 1), (40, 49, 1, 1)]
    chances = [[0.99, 0.01], [0.01, 0.99], [0.99, 0.01]]

    names = _build(pieces, chances, nests=(LEFT_NEST,))

    assert names.name.tolist() == [0, 1, 0]


def test_looks_count_more_than_nests():
    pieces = [(0, 5, 1, 1), (0, 5, 21, 1), (90, 95, 1, 1), (90, 95, 21, 1)]
    chances = [[0.9, 0.1], [0.1, 0.9], [0.01, 0.99], [0.99, 0.01]]

    names = _build(pieces, chances, nests=(LEFT_NEST, RIGHT_NEST))

    assert names.name.tolist() == [0, 1, 1, 0]


def test_no_name_is_given_twice_in_one_moment():
    pieces = [(0, 5, 0, 0), (0, 5, 9, 9), (0, 5, 0, 9)]
    chances = [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.1, 0.3]]

    names = _build(pieces, chances)

    assert names.name.tolist() == [0, 1, 2]


def test_the_name_of_a_person_wins():
    pieces = [(0, 9, 0, 0), (0, 9, 9, 9)]
    chances = [[0.99, 0.01], [0.01, 0.99]]

    names = _build(pieces, chances, given={0: 1})

    assert names.name.tolist() == [1, 0]
    assert names.confidence.tolist() == pytest.approx([1, 0.01])


def test_names_of_a_person_stand_even_if_no_path_can_join_them():
    # Nobody can run 50 body lengths in one moment, but the person knows better.
    pieces = [(0, 9, 0, 0), (10, 19, 50, 0), (10, 19, 0, 0)]
    chances = [[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]]

    names = _build(pieces, chances, given={0: 0, 1: 0})

    assert names.name[:2].tolist() == [0, 0]
    assert names.name[2] != 0


def test_a_search_that_takes_too_long_says_what_to_do():
    config = replace(IdentityConfig(), longest_search=0.0)

    with pytest.raises(IdentityError, match="Name more pieces"):
        _build([(0, 9, 0, 0), (0, 9, 9, 9)], [UNDECIDED, UNDECIDED], config=config)

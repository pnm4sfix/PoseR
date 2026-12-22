"""Tests for poser.core.identity.heading."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from poser.core.identity.heading import (
    HeadingEstimator,
    share_with_neighbours,
    split_at_turns,
)
from poser.core.identity.pictures import CropBuilder
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks

from ...conftest import FRAME_STEP, MOMENTS


def test_a_clear_picture_decides_its_unclear_neighbours():
    evidence = np.array([0.0, 0.1, 6.0, -0.2, 0.0])

    chance = share_with_neighbours(evidence, angle=np.zeros(5))

    assert (chance > 0.85).all()


def test_the_sides_swap_when_the_cut_out_was_turned_around():
    # The axis of a body has no direction, so 0 and 180 degrees are the same body.
    evidence = np.array([6.0, 0.0])

    chance = share_with_neighbours(evidence, angle=np.radians([0, 180]))

    assert chance[0] > 0.9
    assert chance[1] < 0.1


def test_pieces_are_split_where_the_body_turns_sharply():
    piece = np.array([0, 1, 0, 1, 0, 1])
    angle = np.array([0, 0, 85, 10, 80, 185])

    part = split_at_turns(piece, angle, turn_limit=0.45)

    # Piece 0 turns by 85 degrees. Piece 1 only seems to turn by 175.
    assert part.tolist() == [0, 2, 1, 2, 1, 2]


@pytest.mark.parametrize("moments", [18, 24, 40, 700])
def test_training_and_judged_pictures_are_kept_apart(moments):
    # In clips under 25 moments the pause between them was too short.
    config = IdentityConfig()
    recording = SimpleNamespace(
        moment=np.arange(moments), moment_count=moments, angle=np.zeros(moments)
    )
    heading = HeadingEstimator(config, recording, None, None, torch.device("cpu"))

    judged_once = np.zeros(moments, int)
    for group in range(config.heading_groups):
        is_training, is_judged = heading._split_moments(group)
        judged_once += is_judged
        distance = np.flatnonzero(is_training)[:, None] - np.flatnonzero(is_judged)
        assert np.abs(distance).min(initial=99) > config.heading_pause

    assert (judged_once == 1).all()


def test_the_heads_of_sitting_animals_are_found_by_their_looks(cage):
    config = replace(IdentityConfig(), heading_epochs=4, heading_pause=1)
    recording = Recording(Masks(cage.masks), cage.video_path, FRAME_STEP)
    # Every picture is a piece of its own, so no neighbour can help.
    alone = np.arange(len(recording))
    pictures = CropBuilder(config, recording, np.tile([0, 1, 2], MOMENTS)).build()
    motion = pictures.body_motion.copy()
    is_running = np.abs(motion) > config.clear_motion
    seems_to_sit = is_running & (recording.moment % 5 == 0)
    pictures.body_motion[seems_to_sit] = 0
    heading = HeadingEstimator(config, recording, alone, pictures, torch.device("cpu"))

    shares = list(heading.iter_training())

    assert shares == sorted(shares)
    assert shares[-1] == 1
    is_right = (heading.head_right > 0.5) == (motion > 0)
    assert is_right[is_running & ~seems_to_sit].all()
    assert is_right[seems_to_sit].mean() > 0.75  # half of them by chance

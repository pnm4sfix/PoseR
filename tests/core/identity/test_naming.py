"""Tests for poser.core.identity.naming."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from poser.core.identity.naming import NameTrainer
from poser.core.identity.pictures import CropBuilder
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks
from poser.models.identity_nets import FingerprintNet

from ...conftest import FRAME_STEP, MOMENTS

ANIMAL = np.tile([0, 1, 2], MOMENTS)  # the true name of each picture


@pytest.fixture
def trainer(cage) -> NameTrainer:
    config = replace(
        IdentityConfig(),
        name_steps=30,
        name_batch=24,
        name_seeds=(11,),
        hint_moments=4,
        brake_weight=0,  # the network knows nothing yet that is worth keeping
    )
    recording = Recording(
        Masks(cage.masks), cage.video_path, frames_per_moment=FRAME_STEP
    )
    pictures = CropBuilder(config, recording, ANIMAL).build()
    pictures.turn_heads_right((pictures.body_motion > 0).astype(float))
    torch.manual_seed(0)
    start = FingerprintNet(config.fingerprint_size)
    piece = ANIMAL + 3 * (recording.moment // 10)
    return NameTrainer(
        config, start, recording.moment, piece, pictures, torch.device("cpu")
    )


def test_one_example_is_worth_as_much_as_many(trainer):
    # The first animal was named in one piece, the others in three.
    examples = [[0], [1, 4, 7], [2, 5, 8]]

    shares = list(trainer.iter_training(examples))

    assert shares == sorted(shares)
    assert trainer.chances.shape == (len(ANIMAL), 3)
    np.testing.assert_allclose(trainer.chances.sum(axis=1), 1)
    named_right = trainer.chances.argmax(axis=1) == ANIMAL
    assert named_right[ANIMAL == 0].mean() > 0.9
    assert named_right.mean() > 0.9


def test_free_hints_that_are_broken_cost_more(trainer):
    # Pictures 0 and 1 are two animals in one moment; the partners show the same two.
    hinted, one, two = np.array([0, 1]), [0.98, 0.01, 0.01], [0.01, 0.98, 0.01]

    def cost(chances: list, partners: list) -> float:
        error = trainer._measure_hint_error(
            torch.tensor(chances), torch.tensor(partners), hinted
        )
        return float(error)

    kept = cost([one, two], [one, two])
    assert kept < 0.1
    assert cost([one, two], [two, one]) > kept + 1  # one piece got two names
    assert cost([one, one], [one, one]) > kept + 1  # two animals got the same name


def test_the_brake_keeps_the_network_near_its_start(trainer):
    named = [[np.flatnonzero(ANIMAL == animal)] for animal in range(3)]

    def drift(brake: float) -> float:
        trainer._config = replace(trainer._config, name_steps=5, brake_weight=brake)
        network = FingerprintNet(trainer._config.fingerprint_size)
        network.load_state_dict(trainer._start.state_dict())
        names = torch.nn.Linear(trainer._config.fingerprint_size, 3)
        list(trainer._iter_steps(network, names, named, seed=0))
        before = trainer._start.parameters()
        with torch.no_grad():
            steps = [((a - b) ** 2).sum() for a, b in zip(network.parameters(), before)]
        return float(sum(steps))

    assert drift(brake=100) < drift(brake=0) / 2

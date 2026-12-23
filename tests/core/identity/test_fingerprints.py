"""Tests for poser.core.identity.fingerprints."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from poser.core.identity.fingerprints import FingerprintTrainer, PairSampler
from poser.core.identity.pictures import CropBuilder, to_tensor
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks

from ...conftest import MOMENTS


def test_a_partner_shows_the_same_animal_at_another_time():
    moment = np.array([0, 1, 2, 3, 3, 4])
    part = np.array([0, 0, 0, 0, 1, 2])
    sampler, random = PairSampler(moment, part), np.random.default_rng(0)

    partners = {sampler.find_partner(0, random) for _ in range(30)}

    assert partners == {2, 3}  # not its direct neighbour, picture 1


def test_a_picture_without_a_partner_is_paired_with_itself():
    sampler = PairSampler(np.array([0, 1]), part=np.array([0, 1]))

    assert sampler.find_partner(1, np.random.default_rng(0)) == 1


def test_a_short_recording_gives_all_its_moments():
    sampler = PairSampler(np.array([0, 0, 1, 5]), part=np.arange(4))

    pictures = sampler.pick_pictures(56, np.random.default_rng(0))

    assert sorted(pictures) == [0, 1, 2, 3]


def test_a_batch_has_as_many_pictures_however_many_animals_are_in_sight():
    # Eight animals in every moment took four times as long as two.
    for animals in (2, 8):
        moment = np.repeat(np.arange(200), animals)
        sampler = PairSampler(moment, part=np.arange(len(moment)))

        assert len(sampler.pick_pictures(64, np.random.default_rng(0))) == 64


def test_a_mask_on_every_frame_leaves_one_view(cage):
    recording = Recording(Masks(cage.masks), cage.video_path, IdentityConfig())
    recording.frame_step = 1
    config, number = IdentityConfig(), np.arange(len(recording))
    pictures = CropBuilder(config, recording, number).build()
    trainer = FingerprintTrainer(
        config, recording.moment, number, number, pictures, torch.device("cpu")
    )

    views = trainer._pick_views(number, number, np.random.default_rng(0))

    assert pictures.view_count == 1
    assert (views == 0).all()


def test_the_network_learns_to_tell_the_animals_apart(cage):
    config = replace(IdentityConfig(), fingerprint_steps=30, pictures_per_batch=24)
    recording = Recording(Masks(cage.masks), cage.video_path, config)
    animal = np.tile([0, 1, 2], MOMENTS)
    pictures = CropBuilder(config, recording, animal).build()
    pictures.turn_heads_right((pictures.body_motion > 0).astype(float))
    # Two pieces per animal, so the network never hears that they belong together.
    piece = animal + 3 * (recording.moment >= MOMENTS // 2)
    trainer = FingerprintTrainer(
        config, recording.moment, piece, piece, pictures, torch.device("cpu")
    )

    shares = list(trainer.iter_training(animal_count=3))

    assert shares == sorted(shares)
    with torch.no_grad():
        images = to_tensor(pictures.inside[:, 3], torch.device("cpu"))
        numbers = trainer.network.for_comparing(images).numpy()
    similarity = numbers @ numbers.T
    is_same = animal[:, None] == animal[None]
    is_other_piece = piece[:, None] != piece[None]
    assert similarity[is_same & is_other_piece].mean() > 0.7
    assert similarity[~is_same].mean() < 0.3

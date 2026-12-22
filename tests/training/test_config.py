"""Tests for poser.training.config."""

from __future__ import annotations

import pytest

from poser.training.config import DataConfig, TrainingConfig


@pytest.mark.parametrize(
    ("data", "steps"),
    [
        ({}, ["center", "align", "pad"]),
        ({"align_data": False}, ["center", "pad"]),
        ({"center_data": False}, ["align", "pad"]),
        ({"transforms": ["center", "pad_flip"]}, ["center", "pad_flip"]),
        # T2 is the length the model is given, so clips are padded in any case.
        ({"transforms": ["center"]}, ["center", "pad"]),
    ],
)
def test_steps_follow_the_transforms_and_the_switches(data, steps):
    assert DataConfig(**data).steps == steps


@pytest.mark.parametrize(
    "old_config",
    [
        "layout: zebrafish\ncenter: 5",
        "data_cfg: {center: 5}",
        # Without a centre node the animals were not centred at all.
        "layout: zebrafish",
        "data_cfg: {T: 10}",
        "layout: zebrafish\ntransform: [center, align, pad]",
        "data_cfg: {T: 10}\ntrain_cfg: {transform: [center, align, pad]}",
    ],
)
def test_an_old_config_gets_the_usual_steps(tmp_path, old_config):
    (tmp_path / "decoder_config.yml").write_text(old_config)

    config = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml")

    assert config.data.steps == ["center", "align", "pad"]

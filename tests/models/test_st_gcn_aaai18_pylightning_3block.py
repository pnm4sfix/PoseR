"""Tests for poser.models.st_gcn_aaai18_pylightning_3block."""

from __future__ import annotations

import torch

from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.training.config import TrainingConfig


def test_a_batch_without_labelled_frames_gives_no_validation_loss(monkeypatch):
    # The loss of no frames is NaN, which would end a training that goes well.
    model = ST_GCN_18.from_training_config(TrainingConfig())
    logged = []
    monkeypatch.setattr(model, "log", lambda name, *args, **kwargs: logged.append(name))
    model.on_validation_epoch_start()
    clips = torch.randn(2, 3, 10, 9, 1)

    model.validation_step((clips, torch.tensor([-1, -1])), 0)
    assert logged == []

    model.validation_step((clips, torch.tensor([-1, 1])), 0)
    assert logged == ["val_loss"]

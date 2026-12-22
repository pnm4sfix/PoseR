"""Tests for poser.training.trainer."""

from __future__ import annotations

import lightning.pytorch as pl
import numpy as np
import pytest
from lightning.pytorch.loggers.logger import DummyLogger
from lightning.pytorch.tuner import Tuner

from poser.core.exceptions import TrainingError
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.training.config import TrainingConfig
from poser.training.data_prep import prepare_dataset
from poser.training.trainer import PoseRTrainer


def test_auto_lr_reaches_the_optimiser(tmp_path, monkeypatch):
    # The finder writes its choice to model.learning_rate, but the built-in
    # model builds its optimiser from _optimiser_config, so fit trained at the
    # rate the config started with.
    config = TrainingConfig(
        optimiser={"auto_lr": True, "scheduler": "none"}, output_dir=tmp_path
    )
    model = ST_GCN_18.from_training_config(config)

    def choose_half(self, model, **kwargs):
        model.learning_rate = 0.5

    monkeypatch.setattr(Tuner, "lr_find", choose_half)
    monkeypatch.setattr(pl.Trainer, "fit", lambda self, *args, **kwargs: None)

    PoseRTrainer(config).fit(model, train_loader=None)

    assert model.configure_optimizers().defaults["lr"] == 0.5


def test_training_fails_when_the_loss_is_not_a_number(tmp_path):
    # It stopped after the first epoch and was reported as a success.
    np.save(tmp_path / "rec_pose.npy", np.ones((3, 40, 9, 1)))
    np.save(tmp_path / "rec_labels.npy", np.arange(40) % 2)
    config = TrainingConfig(
        data={"T": 10, "T2": 10},
        optimiser={"learning_rate": 1e30, "scheduler": "none"},
        trainer={"max_epochs": 3, "accelerator": "cpu"},
        output_dir=tmp_path / "runs",
    )
    loaders = prepare_dataset([tmp_path / "rec_pose.npy"], config)
    model = ST_GCN_18.from_training_config(config)

    with pytest.raises(TrainingError, match="val_loss is nan after epoch 1"):
        PoseRTrainer(config, logger=DummyLogger()).fit(model, *loaders)

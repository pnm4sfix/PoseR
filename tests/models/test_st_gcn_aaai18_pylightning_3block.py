"""Tests for poser.models.st_gcn_aaai18_pylightning_3block."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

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


def _with_class_weights(class_weights) -> ST_GCN_18:
    return ST_GCN_18.from_training_config(
        TrainingConfig(
            model={"num_class": 3}, trainer={"class_weights": class_weights}
        )
    )


@pytest.mark.parametrize("class_weights", [None, [1.0, 50.0, 1.0]])
def test_class_weights_reach_the_training_loss(monkeypatch, class_weights):
    # They were accepted and never used.
    model = _with_class_weights(class_weights)
    model.setup("fit")
    model.on_train_start()
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    output, labels = torch.randn(4, 3), torch.tensor([0, 1, 2, 0])
    monkeypatch.setattr(model, "forward", lambda clips: output)

    loss = model.training_step((None, labels), 0)

    weights = None if class_weights is None else torch.tensor(class_weights)
    assert loss == F.cross_entropy(output, labels, weight=weights)
    # A decoder is opened without a config, so nothing extra may be stored in it.
    assert "class_weights" not in model.state_dict()


def test_a_wrong_number_of_class_weights_is_rejected():
    with pytest.raises(ValueError, match="1 class_weights .* 3 classes"):
        _with_class_weights([5.0])


def test_unlabelled_frames_do_not_count_in_the_training_accuracy(monkeypatch):
    # The accuracy took -1 for one more class, which stopped the training.
    model = ST_GCN_18.from_training_config(TrainingConfig())
    model.on_train_start()
    logged = {}
    monkeypatch.setattr(
        model, "log", lambda name, value, **kwargs: logged.update({name: value})
    )
    output = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 0.0]])
    monkeypatch.setattr(model, "forward", lambda clips: output)

    model.training_step((None, torch.tensor([0, 1, 1, -1])), 0)

    assert logged["train_acc"] == pytest.approx(2 / 3)


def test_a_batch_without_labelled_frames_is_not_trained_on(monkeypatch):
    # The loss of no frames is NaN, and one step with it ruins every weight.
    model = ST_GCN_18.from_training_config(TrainingConfig())
    model.on_train_start()
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    clips = torch.randn(2, 3, 10, 9, 1)

    assert model.training_step((clips, torch.tensor([-1, -1])), 0) is None

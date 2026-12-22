"""Tests for poser.models.st_gcn_aaai18_pylightning_3block."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from poser.core.scoring import class_names_from_checkpoint
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.skeletons.base import YAMLSkeletonSpec
from poser.skeletons.loader import yaml_to_graph
from poser.skeletons.registry import SkeletonRegistry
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


def _scheduler(name: str, max_epochs: int = 1):
    """The optimiser and the learning rate schedule that a config asks for."""
    model = ST_GCN_18.from_training_config(
        TrainingConfig(
            optimiser={"scheduler": name, "learning_rate": 0.1},
            trainer={"max_epochs": max_epochs},
        )
    )
    chosen = model.configure_optimizers()
    return chosen["optimizer"], chosen["lr_scheduler"]["scheduler"]


@pytest.mark.parametrize(
    ("max_epochs", "epochs_at_each_rate"), [(9, (3, 3, 3)), (50, (17, 17, 16))]
)
def test_step_divides_the_rate_by_ten_after_each_third(max_epochs, epochs_at_each_rate):
    # It trained at one rate from start to end, like "none".
    optimizer, scheduler = _scheduler("step", max_epochs)

    rates = []
    for _ in range(max_epochs):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    first, second, third = epochs_at_each_rate
    assert rates == pytest.approx([0.1] * first + [0.01] * second + [0.001] * third)


def test_reduce_on_plateau_can_be_chosen_and_lowers_the_rate():
    # The model had it, but the config refused the name.
    optimizer, scheduler = _scheduler("reduce_on_plateau")

    for _ in range(7):
        scheduler.step(1.0)  # the same validation loss, epoch after epoch

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


@pytest.mark.parametrize("strategy", ["spatial", "distance", "uniform"])
def test_a_decoder_of_a_custom_skeleton_can_be_trained_and_opened(tmp_path, strategy):
    # The strategy decides how many matrices the graph has, so opening needs it too.
    skeleton = YAMLSkeletonSpec(
        {
            "name": "my_snake",
            "num_nodes": 4,
            "edges": [[0, 1], [1, 2], [2, 3]],
            "center_node": 1,
            "partition_strategy": strategy,
        }
    )
    SkeletonRegistry.register(skeleton)
    expected = torch.tensor(yaml_to_graph(skeleton).A, dtype=torch.float32)

    model = ST_GCN_18.from_training_config(TrainingConfig(model={"layout": "my_snake"}))
    torch.testing.assert_close(model.A, expected)

    checkpoint = {"state_dict": model.state_dict(), "pytorch-lightning_version": "2.0"}
    torch.save(checkpoint, tmp_path / "decoder.ckpt")
    torch.testing.assert_close(ST_GCN_18.load_from(tmp_path / "decoder.ckpt").A, expected)


def test_a_list_of_edges_becomes_the_graph_of_the_network():
    config = TrainingConfig(model={"layout": [(0, 1), (1, 2)], "num_nodes": 4})

    connected = ST_GCN_18.from_training_config(config).A.sum(dim=0) > 0

    assert connected.int().tolist() == [
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 1],
    ]


def test_a_decoder_stores_the_names_of_its_classes():
    config = TrainingConfig(
        data={"labels_to_ignore": ["rest"]},
        behaviour_schema={"labels": {0: "other", 1: "swim", 2: "rest"}},
    )
    stored = dict(ST_GCN_18.from_training_config(config).hparams)
    classes = class_names_from_checkpoint({"hyper_parameters": stored})
    assert classes.names == {0: "other", 1: "swim", 2: "rest"}
    assert classes.ignored == frozenset({"rest"})

    # Recordings without a *_schema.json leave the behaviours without names, and some
    # older configs give them numbers.
    for labels in ({}, {0: "0", 1: "1"}):
        config = TrainingConfig(behaviour_schema={"labels": labels})
        stored = dict(ST_GCN_18.from_training_config(config).hparams)
        assert class_names_from_checkpoint({"hyper_parameters": stored}) is None

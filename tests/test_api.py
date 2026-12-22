"""Tests for poser.api."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from poser.api import PoseR
from poser.core.batch import BatchRunner
from poser.core.io import save_coords_as
from poser.core.settings import settings
from poser.skeletons.registry import _SkeletonRegistry
from poser.training.config import TrainingConfig


def test_batch_writes_under_data_batch_by_default(tmp_path, monkeypatch):
    # It used to write to batch_output/ in whatever folder Python started in.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    seen = {}

    def record(batch_runner):
        seen["output_dir"] = batch_runner._job.output_dir
        return []

    monkeypatch.setattr(BatchRunner, "run", record)

    PoseR().batch([tmp_path / "rec_DLC.h5"])

    assert seen["output_dir"] == str(tmp_path / "data" / "batch")


@pytest.mark.parametrize(
    ("in_config", "in_call", "missing"),
    [({}, None, 0), ({"confidence_threshold": 0.6}, None, 2),
     ({}, 0.4, 1), ({"confidence_threshold": 0.6}, 0, 0)],
)
def test_load_uses_the_confidence_threshold(tmp_path, in_config, in_call, missing):
    x = np.arange(4.0)[None]
    ci = np.array([[0.9, 0.3, 0.5, 0.9]])
    save_coords_as({"ind1": {"x": x, "y": x, "ci": ci}}, tmp_path / "rec.h5")
    poser = PoseR(TrainingConfig(data=in_config))

    coords = poser.load(tmp_path / "rec.h5", confidence_threshold=in_call)

    assert np.isnan(coords["ind1"]["x"]).sum() == missing


def test_train_hands_the_skeleton_of_the_project_on(tmp_path, monkeypatch):
    # The config went to a folder without the skeleton file, so the training that
    # was started there did not know the layout.
    (tmp_path / "my_fish.yaml").write_text(
        "name: my_fish\nnum_nodes: 3\nedges: [[0, 1], [1, 2]]\ncenter_node: 1"
    )
    (tmp_path / "decoder_config.yml").write_text("model: {layout: my_fish}")
    commands = []
    monkeypatch.setattr(subprocess, "Popen", commands.append)

    PoseR(tmp_path / "decoder_config.yml").train(["rec_pose.npy"], blocking=False)

    [command] = commands
    config = Path(command[command.index("--config") + 1])
    assert TrainingConfig.from_yaml(config).model.layout == "my_fish"
    elsewhere = _SkeletonRegistry()  # that of the training process
    elsewhere.register_folder(config.parent)
    assert elsewhere.get("my_fish").edges == [[0, 1], [1, 2]]

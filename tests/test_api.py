"""Tests for poser.api."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from poser.api import PoseR
from poser.core.batch import BatchRunner
from poser.core.inference import Inference
from poser.core.io import save_coords_as
from poser.core.schemas.training import TrainingConfig
from poser.core.settings import settings
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.skeletons.registry import _SkeletonRegistry

V = 9


@pytest.fixture
def fish() -> dict:
    """Pose data of a fish that rests and wriggles at frames 100-130 and 250-280.

    Its 400 frames are not a multiple of 3, and it swims at x = 500, y = 100.
    """
    moving = np.zeros(400)
    moving[100:130] = moving[250:280] = 1
    wave = np.arange(400) / 3 + np.arange(V)[:, None]
    x = 500 + 10 * np.arange(V)[:, None] + 5 * moving * np.cos(wave)
    y = 100 + 5 * moving * np.sin(wave)
    return {"ind1": {"x": x, "y": y, "ci": np.full_like(x, 0.9)}}


def test_detect_bouts_finds_where_the_animal_moved(fish):
    # It mixed up body points and frames, and stopped when the number of frames was
    # not a multiple of 3 or when the config named no skeleton.
    bouts = PoseR().detect_bouts(fish)

    assert len(bouts) == 2
    for bout, middle in zip(bouts, (115, 265)):
        assert set(bout) == {"start", "end"}
        assert bout["start"] < middle < bout["end"]


@pytest.mark.parametrize("method", ["orthogonal", "egocentric"])
@pytest.mark.parametrize(("threshold", "found"), [(0, 2), (0.6, 1)])
def test_detect_bouts_leaves_out_uncertain_ones(fish, method, threshold, found):
    fish["ind1"]["ci"][:, 200:] = 0.3  # the second bout is tracked badly
    poser = PoseR(TrainingConfig(data={"confidence_threshold": threshold}))

    assert len(poser.detect_bouts(fish, method=method)) == found


def test_preprocess_gives_each_bout_as_training_does(fish):
    config = TrainingConfig(data={"T": 10, "T2": 30, "center_node": 4, "head_node": 8})
    fish["ind1"]["x"][4, 115] = np.nan  # a missing point must not spread

    clips = PoseR(config).preprocess(fish, [{"start": 100, "end": 130}])

    assert clips.shape == (1, 3, 30, V, 1)
    assert np.isfinite(clips).all()
    assert (clips[0, :2, :, 4] == 0).all()  # centred
    assert clips[0, 0, 0, 8] == pytest.approx(0)  # turned with the head to the top
    assert clips[0, 1, 0, 8] == pytest.approx(40, abs=10)
    assert (clips[0, 2] == 0.9).all()


@pytest.mark.parametrize("data", [{"align_data": False}, {"transforms": ["center"]}])
def test_preprocess_does_not_turn_bouts_when_training_does_not(fish, data):
    config = TrainingConfig(data={"T": 10, "T2": 10, "center_node": 4, **data})

    clips = PoseR(config).preprocess(fish, [{"start": 100, "end": 130}])

    x, y = (fish["ind1"][key][:, 110:120] for key in ("x", "y"))
    expected = np.stack([x - x[4], y[4] - y]).swapaxes(1, 2)  # y points up
    np.testing.assert_allclose(clips[0, :2, ..., 0], expected)


@pytest.fixture
def checkpoint(tmp_path):
    """An untrained decoder, as poser train stores it."""
    config = TrainingConfig(data={"T": 10, "T2": 10, "center_node": 4})
    model = ST_GCN_18.from_training_config(config)
    stored = {key: value for key, value in model.hparams.items() if key != "hparams"}
    path = tmp_path / "decoder.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": stored,
            "pytorch-lightning_version": "2.6.0",
        },
        path,
    )
    return path


def test_predict_labels_every_frame_as_the_inference_panel_does(
    fish, checkpoint, tmp_path
):
    # It stopped with an error whatever it was given.
    save_coords_as(fish, tmp_path / "rec.h5")
    inference = Inference()
    inference.model_load(checkpoint, torch.device("cpu"))
    inference.input_load(tmp_path / "rec.h5")
    inference.input_adapt()
    labels = np.concatenate(list(inference.iter_predictions())).tolist()

    from_file = PoseR().predict(tmp_path / "rec.h5", checkpoint=checkpoint)
    from_memory = PoseR().predict(coords_data=fish, checkpoint=checkpoint)

    assert from_file == from_memory == dict(enumerate(labels))


def _results(poser: PoseR, coords: dict, checkpoint, **individual) -> list:
    """What detect_bouts, preprocess and predict give for one animal of coords."""
    bouts = [{"start": 100, "end": 130}]
    return [
        poser.detect_bouts(coords, **individual),
        poser.preprocess(coords, bouts, **individual).tolist(),
        poser.predict(coords_data=coords, checkpoint=checkpoint, **individual),
    ]


def test_the_first_animal_is_taken_whatever_its_name(fish, checkpoint):
    # The default was ind1, which DeepLabCut files never hold.
    backwards = {key: table[:, ::-1] for key, table in fish["ind1"].items()}
    coords = {"mouse2": fish["ind1"], "mouse1": backwards}

    by_default = _results(PoseR(), coords, checkpoint)

    assert by_default == _results(PoseR(), coords, checkpoint, individual="mouse2")
    assert by_default != _results(PoseR(), coords, checkpoint, individual="mouse1")


def test_an_unknown_animal_is_refused_with_the_names_there_are(fish, checkpoint):
    coords = {"mouse1": fish["ind1"], "mouse2": fish["ind1"]}
    message = "no individual 'ind1'.* mouse1, mouse2"

    with pytest.raises(ValueError, match=message):
        PoseR().detect_bouts(coords, individual="ind1")
    with pytest.raises(ValueError, match=message):
        PoseR().preprocess(coords, [], individual="ind1")
    with pytest.raises(ValueError, match=message):
        PoseR().predict(coords_data=coords, checkpoint=checkpoint, individual="ind1")


def test_the_device_argument_is_used(fish, checkpoint, tmp_path, monkeypatch):
    # It was ignored. Without it, this computer's settings would stop the decoder.
    monkeypatch.setattr(settings, "device", "no-such-device")
    save_coords_as(fish, tmp_path / "rec.h5")
    config = TrainingConfig(data={"T": 10, "T2": 10, "center_node": 4})
    poser = PoseR(config, device="cpu")

    labels = poser.predict(tmp_path / "rec.h5", checkpoint=checkpoint)
    [result] = poser.batch(
        [tmp_path / "rec.h5"], checkpoint=checkpoint, output_dir=tmp_path
    )

    assert len(labels) == 400
    assert (result.status, result.error) == ("ok", "")


def test_a_device_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="no device 'no-such-device'.*'auto'"):
        PoseR(device="no-such-device")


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

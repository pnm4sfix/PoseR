"""Tests for poser.cli.main."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from poser import api
from poser.cli import main
from poser.cli.main import app
from poser.core.batch import BatchRunner
from poser.core.inference import Inference
from poser.core.settings import settings
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.training import data_prep
from poser.training.trainer import PoseRTrainer

runner = CliRunner()


class _StubPoseR:
    """Stands in for poser.api.PoseR, which predict builds."""

    def __init__(self, config=None):
        pass

    def predict(self, pose_file, checkpoint, individual):
        return {0: 1, 1: 0}


def test_train_writes_runs_under_data_runs_by_default(tmp_path, monkeypatch):
    # Runs used to go to poser_runs/ beside the first training file.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.chdir(tmp_path)  # no decoder_config.yml to pick up
    seen = {}

    def stop_before_training(files, cfg):
        seen["output_dir"] = cfg.output_dir
        raise RuntimeError("stop before training")

    monkeypatch.setattr(data_prep, "prepare_dataset", stop_before_training)

    runner.invoke(app, ["train", str(tmp_path / "rec_pose.npy")])

    assert seen["output_dir"] == tmp_path / "data" / "runs"


def test_train_starts_from_the_same_weights_every_time(tmp_path, monkeypatch):
    # The seed was set when the model had been built already.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.chdir(tmp_path)  # no decoder_config.yml to pick up
    np.save(tmp_path / "rec_pose.npy", np.ones((3, 40, 9, 1)))
    np.save(tmp_path / "rec_labels.npy", np.arange(40) % 2)
    starts = []

    def remember_weights(trainer, model, *loaders):
        starts.append(torch.cat([p.detach().flatten() for p in model.parameters()]))

    monkeypatch.setattr(PoseRTrainer, "fit", remember_weights)

    for _ in range(2):
        result = runner.invoke(app, ["train", "rec_pose.npy"])
        assert result.exit_code == 0, result.output

    assert torch.equal(*starts)


def test_predict_writes_under_data_predictions_by_default(tmp_path, monkeypatch):
    # The .json used to land beside the pose file.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "PoseR", _StubPoseR)
    (tmp_path / "rec.h5").touch()

    result = runner.invoke(
        app, ["predict", str(tmp_path / "rec.h5"), "--checkpoint", "decoder.ckpt"]
    )

    assert result.exit_code == 0, result.output
    written = tmp_path / "data" / "predictions" / "rec.predictions.json"
    assert json.loads(written.read_text()) == {"0": 1, "1": 0}


@pytest.mark.parametrize(
    ("pose_file", "message"),
    [
        ("rec.h5", "Decoder checkpoint not found: decoder.ckpt"),
        ("rce.h5", "File not found: rce.h5"),
    ],
)
def test_predict_says_in_plain_words_what_is_wrong(
    tmp_path, monkeypatch, pose_file, message
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.h5").touch()

    result = runner.invoke(app, ["predict", pose_file, "--checkpoint", "decoder.ckpt"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # no traceback
    assert message in result.output


def _save_decoder(path, **hyper_parameters) -> None:
    """Save a decoder of 9 body points that, like a released one, stores no shape."""
    decoder = ST_GCN_18(in_channels=3, num_class=2, graph_cfg={"layout": "zebrafish"})
    checkpoint = {
        "state_dict": decoder.state_dict(),
        "pytorch-lightning_version": "2.6.0",
        "hyper_parameters": hyper_parameters,
    }
    torch.save(checkpoint, path)


def test_predict_npy_writes_under_data_predictions_by_default(tmp_path, monkeypatch):
    # The .npy and .csv used to land beside the pose file.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        ST_GCN_18,
        "forward",
        lambda decoder, windows: torch.tensor([[0.0, 1.0]]).repeat(len(windows), 1),
    )
    pose_file, checkpoint = tmp_path / "rec_pose.npy", tmp_path / "decoder.ckpt"
    np.save(pose_file, np.random.default_rng(0).normal(size=(3, 12, 9, 1)))
    _save_decoder(checkpoint, data_cfg={"T2": 4})

    result = runner.invoke(
        app,
        ["predict-npy", str(pose_file), "--checkpoint", str(checkpoint), "-d", "cpu"],
    )

    assert result.exit_code == 0, result.output
    saved = tmp_path / "data" / "predictions" / "rec_predictions.npy"
    assert np.load(saved).tolist() == [1] * 12
    assert saved.with_suffix(".csv").is_file()


def _windows_predict_npy_decodes(tmp_path, monkeypatch, pose, data_cfg) -> torch.Tensor:
    """What poser predict-npy shows a decoder that stored data_cfg, (N, C, T, V, M)."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    np.save(tmp_path / "rec_pose.npy", pose)
    _save_decoder(tmp_path / "decoder.ckpt", data_cfg=data_cfg)
    seen = []

    def forward(decoder, windows):
        seen.append(windows)
        return torch.zeros(len(windows), 2)

    monkeypatch.setattr(ST_GCN_18, "forward", forward)
    arguments = [tmp_path / "rec_pose.npy", "-w", tmp_path / "decoder.ckpt", "-d", "cpu"]

    result = runner.invoke(app, ["predict-npy", *map(str, arguments)])

    assert result.exit_code == 0, result.output
    return torch.cat(seen)


def test_predict_npy_flips_y_for_a_released_decoder(tmp_path, monkeypatch):
    # It learned bouts, which are flipped, and does not say so.
    windows = _windows_predict_npy_decodes(
        tmp_path,
        monkeypatch,
        pose=np.ones((3, 8, 9, 1)),
        data_cfg={"T2": 4, "transform": ["pad"]},
    )

    assert (windows[:, 1] == -1).all()  # y
    assert (windows[:, [0, 2]] == 1).all()  # x and confidence


def test_predict_npy_cuts_windows_as_long_as_in_training(tmp_path, monkeypatch):
    pose = np.ones((3, 8, 9, 1))
    pose[0] = np.arange(8)[:, None, None]  # x tells the frame

    windows = _windows_predict_npy_decodes(
        tmp_path,
        monkeypatch,
        pose=pose,
        data_cfg={"T": 2, "T2": 6, "transform": ["pad"]},
    )

    assert windows[4, 0, :, 0, 0].tolist() == [3, 4] * 3


def test_predict_npy_decodes_each_animal_on_its_own(tmp_path, monkeypatch):
    # Two animals used to be decoded together, with one label for both.
    monkeypatch.chdir(tmp_path)
    np.save("pair.npy", np.random.default_rng(0).normal(size=(3, 12, 9, 2)))
    _save_decoder("decoder.ckpt", data_cfg={"T2": 4})

    command = ["predict-npy", "pair.npy", "-w", "decoder.ckpt", "-d", "cpu"]
    result = runner.invoke(app, [*command, "-o", "pair"])

    assert result.exit_code == 0, result.output
    for name in ("pair_ind1_predictions", "pair_ind2_predictions"):
        assert np.load(f"{name}.npy").shape == (12,)
        assert (tmp_path / f"{name}.csv").is_file()


@pytest.mark.parametrize(
    ("arguments", "saved"),
    [
        (["fish.day1_pose.npy"], "data/predictions/fish.day1_predictions"),
        (["fish.day1_pose.npy", "-o", "fish.day1"], "fish.day1"),
        (["fish.day1_pose.npy", "-o", "fish.day1.npy"], "fish.day1"),
        (["fish.day1_pose.npy", "-o", "fish.day1.csv"], "fish.day1"),
    ],
)
def test_predict_npy_keeps_dots_in_file_names(tmp_path, monkeypatch, arguments, saved):
    # What followed the last dot was cut, so day 2 was saved over day 1.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    np.save("fish.day1_pose.npy", np.zeros((3, 12, 9, 1)))
    _save_decoder("decoder.ckpt", data_cfg={"T2": 4})

    result = runner.invoke(
        app, ["predict-npy", *arguments, "-w", "decoder.ckpt", "-d", "cpu"]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / f"{saved}.npy").is_file()
    assert (tmp_path / f"{saved}.csv").is_file()


def test_predict_npy_says_in_plain_words_what_is_wrong(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    np.save("mouse_pose.npy", np.zeros((3, 12, 7, 1)))
    np.save("mouse_labels.npy", np.zeros(12))
    _save_decoder("decoder.ckpt")
    (tmp_path / "damaged.ckpt").write_bytes(b"this is not a checkpoint")
    torch.save({"weights": 1}, "foreign.ckpt")

    def says(*arguments, decoder="decoder.ckpt") -> str:
        result = runner.invoke(app, ["predict-npy", *arguments, "-w", decoder])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)  # no traceback
        return " ".join(result.output.split())

    assert "The pose has 7 body points" in says("mouse_pose.npy")
    assert "holds an array of shape (12,), but a pose" in says("mouse_labels.npy")
    for name in ("damaged.ckpt", "foreign.ckpt"):
        assert f"{name} is damaged or is not" in says("mouse_pose.npy", decoder=name)
    assert "no device 'gpu'" in says("mouse_pose.npy", "-d", "gpu")


def test_batch_writes_under_data_batch_by_default(tmp_path, monkeypatch):
    # It used to write to batch_output/ in whatever folder it was started from.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    seen = {}

    def record(batch_runner):
        seen["output_dir"] = batch_runner._job.output_dir
        return []

    monkeypatch.setattr(BatchRunner, "run", record)

    result = runner.invoke(app, ["batch", str(tmp_path / "rec_DLC.h5")])

    assert result.exit_code == 0, result.output
    assert seen["output_dir"] == str(tmp_path / "data" / "batch")


def test_batch_refuses_a_config_that_does_not_exist(tmp_path, monkeypatch):
    # A typing error in the name silently gave the default settings.
    monkeypatch.setattr(BatchRunner, "run", lambda batch_runner: [])
    arguments = ["batch", "rec.h5", "--config", "confg.yml", "-o", str(tmp_path)]

    result = runner.invoke(app, arguments)

    assert result.exit_code == 1
    assert "Config file not found: confg.yml" in result.output


class _FakeYOLO:
    """Stands in for ultralytics.YOLO and records what train() was given."""

    train_kwargs: dict = {}

    def __init__(self, weights):
        pass

    def train(self, **kwargs):
        _FakeYOLO.train_kwargs = kwargs
        self.trainer = SimpleNamespace(save_dir="data/finetune/run")


def test_finetune_writes_under_data_finetune_by_default(tmp_path, monkeypatch):
    # The command passed its own poser_yolo_finetune/ default, relative to the
    # folder it was started from.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_FakeYOLO))
    frames = tmp_path / "frames"
    frames.mkdir()

    result = runner.invoke(app, ["finetune", str(frames)])

    assert result.exit_code == 0, result.output
    assert _FakeYOLO.train_kwargs["project"] == str(tmp_path / "data" / "finetune")


def test_model_repair_writes_under_data_models_by_default(tmp_path, monkeypatch):
    # The repaired copy used to land beside the checkpoint.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    checkpoint = tmp_path / "decoder.ckpt"
    decoder = ST_GCN_18(in_channels=3, num_class=4, graph_cfg={"layout": "zebrafish"})
    torch.save({"state_dict": decoder.state_dict()}, checkpoint)
    config = tmp_path / "decoder_config.yml"
    config.write_text(yaml.safe_dump({"data_cfg": {"V": 9, "center": 4, "T2": 100}}))

    result = runner.invoke(
        app, ["model", "repair", str(checkpoint), "--config", str(config)]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "data" / "models" / "decoder.repaired.ckpt").is_file()


def test_install_torch_replaces_the_installed_build(monkeypatch):
    # pip kept the installed build, because any PyTorch from 2.5 on met the request.
    commands = []
    monkeypatch.setattr(main.subprocess, "check_call", commands.append)

    result = runner.invoke(app, ["install-torch", "--cpu"])

    assert result.exit_code == 0, result.output
    install = [sys.executable, "-m", "pip", "install", "torch>=2.5", "torchvision>=0.20"]
    install += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    assert commands == [install + ["--force-reinstall", "--no-deps"], install]


def test_install_torch_starts_without_pytorch():
    # None in sys.modules is Python's way to say that a package is not installed.
    code = (
        "import sys; sys.modules['torch'] = None; from poser.cli.main import app; "
        "app(['install-torch', '--cpu', '--dry-run'])"
    )

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    assert "Dry run" in done.stdout
    # With --extra-index-url pip may choose the ordinary build instead of the CUDA one.
    assert "pip install torch torchvision --index-url" in done.stderr


def test_a_decoder_without_a_named_layout_can_be_inspected_and_repaired(
    tmp_path, monkeypatch
):
    # Both commands said that no graph has 7 points, so it could not be rebuilt.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    checkpoint = tmp_path / "decoder.ckpt"
    decoder = ST_GCN_18(
        in_channels=3,
        num_class=4,
        graph_cfg={"layout": "auto", "num_nodes_override": 7},
    )
    torch.save(
        {"state_dict": decoder.state_dict(), "pytorch-lightning_version": "2.6.0"},
        checkpoint,
    )
    config = tmp_path / "decoder_config.yml"
    config.write_text(yaml.safe_dump({"data_cfg": {"V": 7, "center": 4, "T2": 20}}))

    inspected = runner.invoke(app, ["model", "inspect", str(checkpoint)])
    repaired = runner.invoke(
        app, ["model", "repair", str(checkpoint), "--config", str(config)]
    )

    assert "auto" in inspected.output
    assert "cannot be rebuilt" not in inspected.output
    assert repaired.exit_code == 0, repaired.output
    # It describes itself, so it loads with no help, and is not taken for a decoder
    # that an earlier version trained the wrong way round.
    copy = tmp_path / "data" / "models" / "decoder.repaired.ckpt"
    ST_GCN_18.load_from_checkpoint(str(copy), weights_only=False)
    np.save(tmp_path / "rec_pose.npy", np.random.default_rng(0).random((3, 30, 7, 1)))
    inference = Inference()
    inference.model_load(copy, torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")
    assert not any("earlier version" in text for text in inference.input_adapt())


@pytest.mark.parametrize(
    ("species", "nodes"), [("zebrafish", (9, 5, 0)), ("ntu_rgbd", (25, 20, 3))]
)
def test_init_writes_the_nodes_of_the_species(tmp_path, species, nodes):
    # Every species got 9 nodes with centre and head at node 0, which switches
    # alignment off without a word.
    result = runner.invoke(app, ["init", str(tmp_path), "--species", species])

    assert result.exit_code == 0, result.output
    config = yaml.safe_load((tmp_path / "decoder_config.yml").read_text())
    data, model = config["data"], config["model"]
    assert (model["num_nodes"], data["center_node"], data["head_node"]) == nodes
    # Made-up names would not match those of the recordings, which stops training.
    assert config["behaviour_schema"]["labels"] == {}


def test_init_refuses_an_unknown_species_and_names_the_known_ones(tmp_path):
    result = runner.invoke(app, ["init", str(tmp_path / "new"), "--species", "cat"])

    assert result.exit_code == 1
    assert "cat" in result.output
    assert "zebrafish" in result.output
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    ("edge", "exit_code", "said"),
    [
        ("[0, 1]", 0, "Valid skeleton: my_fish (2 nodes)"),
        ("[0, 2]", 1, "Validation failed: Edge 0 (0, 2) references invalid node"),
    ],
)
def test_skeleton_validate_says_whether_a_file_is_valid(tmp_path, edge, exit_code, said):
    # It imported a name that does not exist, so it failed for every file.
    skeleton = tmp_path / "my_fish.yaml"
    skeleton.write_text(f"name: my_fish\nnum_nodes: 2\nedges: [{edge}]")

    result = runner.invoke(app, ["skeleton", "validate", str(skeleton)])

    assert result.exit_code == exit_code, result.output
    assert said in " ".join(result.output.split())

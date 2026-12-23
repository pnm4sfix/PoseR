"""A person trains a decoder on several labelled recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from qtpy.QtWidgets import QPushButton
from typer.testing import CliRunner

from poser._panels import analysis_panel, annotation_panel, metrics_panel, train_panel
from poser.cli.main import app
from poser.core.dataset import PoseDataset
from poser.core.io import save_coords_as
from poser.core.scoring import class_names_from_checkpoint, class_names_from_config
from poser.core.session import get_session

V = 9
CONFIG = {
    "data": {"T": 10, "T2": 10, "center_node": 4},
    "trainer": {"batch_size": 8, "max_epochs": 2, "accelerator": "cpu"},
    "optimiser": {"scheduler": "none"},
}


def _film(behaviours: np.ndarray, seed: int) -> np.ndarray:
    """The pose, (C, T, V, M), of a fish that bends left (swim) or right (turn)."""
    rng = np.random.default_rng(seed)
    bend = np.where(behaviours == "turn", 0.2, -0.2)
    angles = bend[:, None] * np.arange(V)
    pose = np.ones((3, len(behaviours), V, 1), dtype=np.float32)
    pose[0, ..., 0] = 300 + np.cumsum(10 * np.cos(angles), axis=1)
    pose[1, ..., 0] = 300 + np.cumsum(10 * np.sin(angles), axis=1)
    pose[:2] += rng.normal(0, 0.3, pose[:2].shape)
    return pose


def _save_recording(
    folder: Path, stem: str, names: list[str], seed: int, shown: tuple = ("swim", "turn")
) -> None:
    """Save what Save Training Data writes, for a session with these names from 0 on."""
    behaviours = np.repeat(shown * 10, 15)
    np.save(folder / f"{stem}_pose.npy", _film(behaviours, seed))
    labels = np.array([names.index(name) for name in behaviours])
    np.save(folder / f"{stem}_labels.npy", labels)
    schema = {str(number): name for number, name in enumerate(names)}
    (folder / f"{stem}_schema.json").write_text(json.dumps(schema))


def test_sessions_that_number_their_behaviours_differently_train_one_decoder(
    run_poser, tmp_path, data_dir
):
    _save_recording(tmp_path, "monday", ["other", "swim", "turn"], seed=1)
    _save_recording(tmp_path, "tuesday", ["other", "turn", "swim"], seed=2)
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(CONFIG))
    behaviours = np.repeat(["swim", "turn"] * 4, 15)
    np.save(tmp_path / "new_pose.npy", _film(behaviours, seed=3))

    files = ["monday_pose.npy", "tuesday_pose.npy"]
    done = run_poser("train", *files, "--name", "run", "--num-class", "3")
    assert done.returncode == 0, done.stdout + done.stderr
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    done = run_poser(
        "predict-npy", "new_pose.npy", "-w", checkpoint, "-o", "new.npy", "-d", "cpu"
    )
    assert done.returncode == 0, done.stdout + done.stderr

    # The numbers are those of the first recording.
    names = np.array(["other", "swim", "turn"])[np.load(tmp_path / "new.npy")]
    assert (names == behaviours).mean() > 0.8


def test_the_starter_config_trains_on_the_behaviours_of_a_recording(
    run_poser, tmp_path
):
    _save_recording(tmp_path, "rec", ["other", "swim", "turn", "rest"], seed=1)

    done = run_poser("init", "--species", "zebrafish", "--classes", "4")
    assert done.returncode == 0, done.stdout + done.stderr
    done = run_poser("train", "rec_pose.npy", "--epochs", "1")

    assert done.returncode == 0, done.stdout + done.stderr
    assert "{0: 'other', 1: 'swim', 2: 'turn', 3: 'rest'}" in done.stdout + done.stderr


def test_a_folder_with_a_behaviour_added_later_trains_from_the_panel(
    open_panel, qtbot, tmp_path, monkeypatch
):
    _save_recording(tmp_path, "fish1", ["other", "swim", "turn"], seed=1)
    later = ["other", "swim", "turn", "rest", "burst"]
    _save_recording(tmp_path, "fish2", later, seed=2, shown=("swim", "rest", "burst"))
    config = tmp_path / "decoder_config.yml"
    config.write_text(yaml.safe_dump(CONFIG))
    monkeypatch.setattr(
        train_panel.QFileDialog, "getOpenFileName", lambda *args: (str(config), "")
    )
    monkeypatch.setattr(
        train_panel.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    panel = open_panel("train")
    buttons = {button.text(): button for button in panel.findChildren(QPushButton)}

    buttons["Browse config YAML…"].click()
    buttons["Add numpy training folder…"].click()
    classes = panel._num_class_spin.value()
    panel._epochs_spin.setValue(1)
    panel._btn_train.click()
    qtbot.waitUntil(panel._btn_train.isEnabled, timeout=300_000)

    assert classes == 5
    said = panel._log_text.toPlainText()
    assert "Training completed successfully" in said, said


def test_behaviours_named_in_another_language_are_trained_and_scored(tmp_path):
    names = ["other", "rückwärts", "állás"]
    _save_recording(tmp_path, "rec", names, seed=1, shown=("rückwärts", "állás"))
    labels = dict(enumerate(names))
    config = tmp_path / "decoder_config.yml"
    text = yaml.safe_dump(
        {**CONFIG, "behaviour_schema": {"labels": labels}}, allow_unicode=True
    )
    config.write_bytes(text.encode("utf-8"))  # as an editor saves it

    # In this process, which reads files as Windows does if it runs there.
    command = ["train", tmp_path / "rec_pose.npy", "-c", config, "-o", tmp_path]
    done = CliRunner().invoke(app, [*map(str, command), "-n", "run"])

    assert done.exit_code == 0, done.output
    checkpoint = torch.load(
        tmp_path / "run" / "checkpoints" / "last.ckpt", weights_only=False
    )
    assert class_names_from_checkpoint(checkpoint).names == labels
    assert class_names_from_config(config).names == labels


def test_a_decoder_trained_without_the_confidence_decodes_x_and_y(
    run_poser, tmp_path, data_dir
):
    _save_recording(tmp_path, "rec", ["other", "swim", "turn"], seed=1)
    config = {
        **CONFIG,
        "data": {**CONFIG["data"], "C": 2},  # as the guide says: 2=xy only
        "model": {"layout": "zebrafish", "num_class": 3},
    }
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(config))
    behaviours = np.repeat(["swim", "turn"] * 4, 15)
    np.save(tmp_path / "new_pose.npy", _film(behaviours, seed=3)[:2])

    done = run_poser("train", "rec_pose.npy", "--name", "run")
    assert done.returncode == 0, done.stdout + done.stderr
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    done = run_poser(
        "predict-npy", "new_pose.npy", "-w", checkpoint, "-o", "new.npy", "-d", "cpu"
    )
    assert done.returncode == 0, done.stdout + done.stderr

    names = np.array(["other", "swim", "turn"])[np.load(tmp_path / "new.npy")]
    assert (names == behaviours).mean() > 0.8


def test_an_old_published_config_trains_a_decoder(run_poser, tmp_path, data_dir):
    names = ["swim", "turn", "unclassified"]
    _save_recording(tmp_path, "rec", names, seed=1, shown=("swim", "turn", "unclassified"))
    (tmp_path / "decoder_config.yml").write_text(
        """
data_cfg:
  T: None
  V: 9
  T2: 10
  numLabels: 2
  center: 4
  classification_dict: {0: "swim", 1: "turn", 2: "unclassified"}
  labels_to_ignore: ["unclassified"]
train_cfg:
  accelerator: "cpu"
  batch_size: 8
  graph_layout: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8]]
  dropout: 0
  num_channels: 2
  transform: None
"""
    )
    behaviours = np.repeat(["swim", "turn"] * 4, 15)
    np.save(tmp_path / "new_pose.npy", _film(behaviours, seed=3)[:2])

    done = run_poser("train", "rec_pose.npy", "--name", "run", "--epochs", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    done = run_poser(
        "predict-npy", "new_pose.npy", "-w", checkpoint, "-o", "new.npy", "-d", "cpu"
    )
    assert done.returncode == 0, done.stdout + done.stderr

    # "unclassified" frames look like "swim" here, so they would spoil the decoder.
    names = np.array(names)[np.load(tmp_path / "new.npy")]
    assert (names == behaviours).mean() > 0.75


def test_the_learning_rate_of_an_old_config_reaches_the_training(
    run_poser, tmp_path, data_dir
):
    _save_recording(tmp_path, "rec", ["swim", "turn"], seed=1)
    old_config = {
        "data_cfg": {"V": 9, "T": 10, "T2": 10, "center": 5},
        "train_cfg": {"graph_layout": "zebrafish", "lr": 0.02, "accelerator": "cpu"},
    }
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(old_config))

    done = run_poser("train", "rec_pose.npy", "--name", "run", "--epochs", "1")
    assert done.returncode == 0, done.stdout + done.stderr

    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # The rate the schedule starts from. It is lower during the first epochs.
    assert trained["optimizer_states"][0]["param_groups"][0]["initial_lr"] == 0.02


def test_the_code_shown_after_saving_loads_the_labels_that_were_given(
    viewer, open_panel, tmp_path, monkeypatch
):
    session = get_session(viewer)
    session.add(tmp_path / "fish.h5")
    session.activate(0)
    x, y, ci = _film(np.repeat(["swim", "turn"], 50), seed=1)[..., 0].swapaxes(1, 2)
    session.active.coords_data = {"ind1": {"x": x, "y": y, "ci": ci}}
    session.active.bouts = [{"start": 20, "end": 40}, {"start": 60, "end": 80}]
    said = []
    for kind in ("information", "question"):
        monkeypatch.setattr(
            annotation_panel.QMessageBox,
            kind,
            lambda *args: said.append(args[2]) or annotation_panel.QMessageBox.Yes,
        )
    monkeypatch.setattr(
        annotation_panel.QFileDialog,
        "getSaveFileName",
        lambda *args: (str(tmp_path / "fish_pose.npy"), ""),
    )
    panel = open_panel("annotation")
    buttons = {button.text(): button for button in panel.findChildren(QPushButton)}

    buttons["↻  Load Bouts from Analysis Panel"].click()
    panel._bout_list.setCurrentRow(0)
    buttons["[1] behaviour_1"].click()
    buttons["Save Training Data (.npy)…"].click()

    # The person copies the code from the message and runs it in that folder.
    code = said[-1].split("Load for training with:")[1].strip()
    monkeypatch.chdir(tmp_path)
    dataset = eval(code, {"np": np, "PoseDataset": PoseDataset})
    loaded = [int(dataset[frame][1]) for frame in (10, 30, 70)]
    assert loaded == [0, 1, -1]  # other, the first behaviour, not labelled yet


def test_a_decoder_trained_here_is_scored_in_the_metrics_panel(
    run_poser, open_panel, tmp_path, data_dir, monkeypatch
):
    names = ["other", "swim", "turn"]
    _save_recording(tmp_path, "monday", names, seed=1)
    _save_recording(tmp_path, "tuesday", names, seed=2)
    config = tmp_path / "decoder_config.yml"
    labels = {"behaviour_schema": {"labels": dict(enumerate(names))}}
    config.write_text(yaml.safe_dump({**CONFIG, **labels}))
    done = run_poser("train", "monday_pose.npy", "--name", "run", "--num-class", "3")
    assert done.returncode == 0, done.stdout + done.stderr
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    predictions = tmp_path / "tuesday_predictions.npy"
    done = run_poser(
        "predict-npy", "tuesday_pose.npy", "-w", checkpoint, "-o", predictions,
        "-d", "cpu",
    )
    assert done.returncode == 0, done.stdout + done.stderr

    panel = open_panel("metrics")
    # The names are in the decoder, and in the config that it was trained with.
    for names_file in (checkpoint, config):
        for button, file in (
            (panel._names_button, names_file),
            (panel._predictions_button, predictions),
            (panel._labels_button, tmp_path / "tuesday_labels.npy"),
        ):
            monkeypatch.setattr(
                metrics_panel.QFileDialog,
                "getOpenFileName",
                lambda *args, file=file: (str(file), ""),
            )
            button.click()
        assert "other, swim, turn" in panel._names_label.text()
    assert panel._score is not None, panel._status.toPlainText()
    assert panel._score.n_scored == 20
    assert panel._score.accuracy > 0.8


def test_a_decoder_without_names_is_not_scored_with_those_of_another(
    run_poser, viewer, open_panel, qtbot, tmp_path, data_dir, monkeypatch
):
    names = ["other", "swim", "turn"]
    _save_recording(tmp_path, "monday", names, seed=1)
    _save_recording(tmp_path, "tuesday", names, seed=2)
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(CONFIG))
    done = run_poser("train", "monday_pose.npy", "--name", "run", "--num-class", "3")
    assert done.returncode == 0, done.stdout + done.stderr
    new, old = data_dir / "runs/run/checkpoints/last.ckpt", tmp_path / "old.ckpt"
    checkpoint = torch.load(new, weights_only=False)
    # Decoders trained by earlier versions stored no names.
    checkpoint["hyper_parameters"]["data_cfg"]["label_dict"] = None
    torch.save(checkpoint, old)
    session = get_session(viewer)
    session.add(tmp_path / "tuesday_pose.npy")
    session.activate(0)
    metrics, page = open_panel("metrics"), open_panel("inference")._decode_page

    def click(button: QPushButton, answer: Path) -> None:
        for dialog in ("getOpenFileName", "getSaveFileName"):
            monkeypatch.setattr(
                metrics_panel.QFileDialog, dialog, lambda *a, **k: (str(answer), "")
            )
        button.click()

    click(metrics._labels_button, tmp_path / "tuesday_labels.npy")
    scores = []
    for decoder in (new, old):
        click(page._browse_button, decoder)
        qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)
        click(page._predict_button, tmp_path / "tuesday_predictions.npy")
        qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)
        scores.append(metrics._summary.text())

    assert "20 bouts scored" in scores[0], page._status.toPlainText()
    assert scores[1] == "Load predictions, hand labels and class names."


def test_frames_saved_one_by_one_train_a_decoder(
    viewer, open_panel, run_poser, tmp_path, data_dir, monkeypatch
):
    session = get_session(viewer)
    session.add(tmp_path / "fish.h5")
    session.activate(0)
    behaviours = np.repeat(["swim", "turn"] * 10, 15)
    x, y, ci = _film(behaviours, seed=1)[..., 0].swapaxes(1, 2)
    session.active.coords_data = {"ind1": {"x": x, "y": y, "ci": ci}}
    frames = np.arange(len(behaviours))
    viewer.add_points(np.outer(frames, [1, 0, 0]))  # gives the viewer its frames
    panel = open_panel("analysis")
    panel._export_type_combo.setCurrentText("Classification (behaviour)")
    monkeypatch.setattr(
        analysis_panel.QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(tmp_path / "classification_frames.h5"), ""),
    )
    monkeypatch.setattr(analysis_panel.QMessageBox, "information", lambda *args: None)
    buttons = {button.text(): button for button in panel.findChildren(QPushButton)}

    for frame in frames[::3]:
        viewer.dims.set_point(0, frame)
        label = 1 if behaviours[frame] == "swim" else 2
        monkeypatch.setattr(panel, "_ask_label", lambda label=label: (label, True))
        buttons["Save Current Frame…"].click()
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(CONFIG))
    done = run_poser(
        "train", "classification_frames.h5", "--name", "run", "--epochs", "10"
    )
    assert done.returncode == 0, done.stdout + done.stderr

    np.save(tmp_path / "new_pose.npy", _film(behaviours, seed=3))
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    done = run_poser(
        "predict-npy", "new_pose.npy", "-w", checkpoint, "-o", "new.npy", "-d", "cpu"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    names = np.array(["other", "swim", "turn"])[np.load(tmp_path / "new.npy")]
    assert (names == behaviours).mean() > 0.8


def test_the_labels_of_a_loaded_session_train_a_decoder_from_the_panel(
    viewer, open_panel, run_poser, qtbot, tmp_path, data_dir, monkeypatch
):
    behaviours = np.repeat(["swim", "turn"] * 10, 15)
    bouts = [
        {"start": start, "end": start + 15, "label": 1 + number % 2}
        for number, start in enumerate(range(0, len(behaviours), 15))
    ]
    # The third recording is done, but nobody labelled its bouts.
    files, entries = ("monday/fish.h5", "tuesday/fish.h5", "tuesday/bare.h5"), []
    for seed, name in enumerate(files):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        x, y, ci = _film(behaviours, seed)[..., 0].swapaxes(1, 2)
        save_coords_as({"ind1": {"x": x, "y": y, "ci": ci}}, path)
        entry = {"pose_path": str(path), "status": "done"}
        entries.append({**entry, "bouts": [] if "bare" in name else bouts})
    names = {"0": "other", "1": "swim", "2": "turn"}
    saved = {"entries": entries, "active_idx": None, "behaviour_labels": names}
    (tmp_path / "session.json").write_text(json.dumps(saved))
    get_session(viewer).load(tmp_path / "session.json")
    config = tmp_path / "decoder_config.yml"
    config.write_text(yaml.safe_dump(CONFIG))
    monkeypatch.setattr(
        train_panel.QFileDialog, "getOpenFileName", lambda *args: (str(config), "")
    )
    said = []
    monkeypatch.setattr(
        train_panel.QMessageBox, "information", lambda *args: said.append(args[2])
    )
    panel = open_panel("train")
    buttons = {button.text(): button for button in panel.findChildren(QPushButton)}

    buttons["Browse config YAML…"].click()
    buttons["Use session files (done only)"].click()
    qtbot.waitUntil(lambda: "file(s)" in panel._file_list_label.text(), timeout=60_000)
    panel._run_name_edit.setText("run")
    panel._btn_train.click()
    qtbot.waitUntil(panel._btn_train.isEnabled, timeout=300_000)

    log = panel._log_text.toPlainText()
    assert "Training completed successfully" in log, log
    assert "bare: no bout is labelled" in said[-1]
    np.save(tmp_path / "new_pose.npy", _film(behaviours, seed=5))
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    done = run_poser(
        "predict-npy", "new_pose.npy", "-w", checkpoint, "-o", "new.npy", "-d", "cpu"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    names = np.array(["other", "swim", "turn"])[np.load(tmp_path / "new.npy")]
    assert (names == behaviours).mean() > 0.8

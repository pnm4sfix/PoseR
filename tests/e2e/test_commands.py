"""A person decodes recordings from the terminal and from Python scripts."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from poser import PoseR, TrainingConfig
from poser._panels.helpers import decode_page
from poser.core.io import read_classification_h5, save_coords_as
from poser.core.session import get_session
from poser.core.settings import settings

V = 9
LEFT, RIGHT = 0, 1


def _swim(seed: int, bouts: int) -> tuple[dict, np.ndarray]:
    """A fish that bends left, then right, and so on, 15 frames each.

    Returns:
        Its x, y and confidence, each (V, T), and one label per frame.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(bouts) % 2, 15)
    heading = np.repeat(rng.uniform(-np.pi, np.pi, bouts), 15)
    bend = np.where(labels == LEFT, -0.2, 0.2)
    angles = heading + bend * np.arange(V)[:, None]
    x = 300 + np.cumsum(10 * np.cos(angles), axis=0) + rng.normal(0, 0.3, angles.shape)
    y = 300 + np.cumsum(10 * np.sin(angles), axis=0) + rng.normal(0, 0.3, angles.shape)
    return {"x": x, "y": y, "ci": np.ones_like(x)}, labels


@pytest.fixture(scope="module")
def training_folder(tmp_path_factory) -> Path:
    """The folder where poser train taught a decoder left and right turns, once."""
    folder = tmp_path_factory.mktemp("training")
    fish, labels = _swim(seed=1, bouts=20)
    pose = np.stack([fish[key].T for key in ("x", "y", "ci")])[..., np.newaxis]
    np.save(folder / "rec_pose.npy", pose)
    np.save(folder / "rec_labels.npy", labels)
    config = {
        "data": {"center_node": 4, "T": 10, "T2": 10},
        "model": {"layout": "zebrafish"},
        "optimiser": {"scheduler": "none"},
        "trainer": {"batch_size": 8, "max_epochs": 2, "accelerator": "cpu"},
    }
    (folder / "training.yml").write_text(yaml.safe_dump(config))
    command = ["train", "rec_pose.npy", "--config", "training.yml", "--output", "runs"]
    done = subprocess.run(
        [sys.executable, "-m", "poser.cli.main", *command],
        cwd=folder,
        env={**os.environ, "POSER_DATA_DIR": str(folder), "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=600,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return folder


@pytest.fixture
def decoder(training_folder, tmp_path) -> Path:
    """The checkpoint of that decoder; its training.yml is put into tmp_path."""
    shutil.copy(training_folder / "training.yml", tmp_path)
    return training_folder / "runs" / "run" / "checkpoints" / "last.ckpt"


def test_a_new_recording_is_decoded_from_the_terminal_and_from_python(
    decoder, run_poser, tmp_path, data_dir
):
    fish, labels = _swim(seed=2, bouts=9)
    save_coords_as({"ind1": fish}, tmp_path / "new.h5")

    done = run_poser("predict", "new.h5", "--checkpoint", decoder)
    in_python = PoseR().predict(tmp_path / "new.h5", checkpoint=decoder)

    assert done.returncode == 0, done.stdout + done.stderr
    saved = data_dir / "predictions" / "new.predictions.json"
    predictions = json.loads(saved.read_text())
    assert list(predictions) == [str(frame) for frame in range(len(labels))]
    assert (np.array(list(predictions.values())) == labels).mean() > 0.6
    assert list(in_python.values()) == list(predictions.values())


def test_every_hand_labelled_bout_is_found_and_prepared_in_python(recording):
    config = {
        "data": {"fps": 330, "T": 82, "T2": 300},
        "model": {"layout": "zebrafishlarvae"},
    }
    p = PoseR(TrainingConfig(**config))
    coords = p.load(recording / "test_DLC_file.h5")

    bouts = p.detect_bouts(coords, individual="individual1")
    clips = p.preprocess(coords, bouts, individual="individual1")

    by_hand = read_classification_h5(recording / "test_classification_file.h5")
    middles = [(b["start"] + b["stop"]) / 2 for b in by_hand[1].values()]
    assert all(any(b["start"] < m < b["end"] for b in bouts) for m in middles)
    assert clips.shape == (len(bouts), 3, 300, 19, 1)
    assert np.isfinite(clips).all()


def test_the_animals_of_a_deeplabcut_file_need_no_guessing(
    decoder, run_poser, tmp_path, data_dir
):
    first, labels = _swim(seed=2, bouts=8)
    second = _swim(seed=3, bouts=9)[0]  # it turns the other way at every moment
    later = {key: table[:, 15:] for key, table in second.items()}
    columns = {
        ("scorer", animal, f"point{v}", name): pose[key][v]
        for animal, pose in (("mouse1", first), ("mouse2", later))
        for v in range(V)
        for name, key in (("x", "x"), ("y", "y"), ("likelihood", "ci"))
    }
    table = pd.DataFrame(columns)
    table.columns.names = ["scorer", "individuals", "bodyparts", "coords"]
    table.to_hdf(tmp_path / "mice.h5", key="df_with_missing")

    done = run_poser("predict", "mice.h5", "--checkpoint", decoder)
    p = PoseR()
    with pytest.raises(ValueError, match="Choose one of: mouse1, mouse2"):
        p.detect_bouts(p.load(tmp_path / "mice.h5"), individual="ind1")

    assert done.returncode == 0, done.stdout + done.stderr
    saved = data_dir / "predictions" / "mice.predictions.json"
    predictions = list(json.loads(saved.read_text()).values())
    assert (np.array(predictions) == labels).mean() > 0.6


def test_decoding_from_python_runs_on_the_chosen_device(decoder, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="poser")
    fish, labels = _swim(seed=2, bouts=8)
    save_coords_as({"ind1": fish}, tmp_path / "new.h5")
    with pytest.raises(ValueError, match="no device 'gpu'"):
        PoseR(config=tmp_path / "training.yml", device="gpu")
    p = PoseR(config=tmp_path / "training.yml", device="cpu")

    predictions = p.predict(tmp_path / "new.h5", checkpoint=decoder)
    [result] = p.batch([tmp_path / "new.h5"], checkpoint=decoder)

    assert len(predictions) == len(labels)
    assert result.success, result.error
    assert len(pd.read_csv(result.output_path)) > 0
    messages = [message for message in caplog.messages if "Using device" in message]
    assert messages
    assert all(message.startswith("Using device cpu") for message in messages)


def test_batch_needs_no_config_to_decode_as_the_decoder_was_trained(
    decoder, run_poser, tmp_path
):
    save_coords_as({"ind1": _swim(seed=2, bouts=9)[0]}, tmp_path / "new.h5")
    command = ["batch", "new.h5", "--checkpoint", decoder]

    misspelt = run_poser(*command, "--config", "trainin.yml", "--output", "a")
    alone = run_poser(*command, "--output", "b")
    [with_config] = PoseR(tmp_path / "training.yml").batch(
        [tmp_path / "new.h5"], checkpoint=decoder, output_dir=tmp_path / "c"
    )

    assert misspelt.returncode == 1
    assert "Config file not found: trainin.yml" in misspelt.stdout
    assert "Assuming 25 frames per second" in alone.stderr
    bouts = pd.read_csv(tmp_path / "b" / "new_bouts.csv")
    assert bouts.equals(pd.read_csv(with_config.output_path))
    assert set(bouts["label"]) == {LEFT, RIGHT}


def test_batch_decodes_both_animals_of_a_recording(decoder, run_poser, tmp_path):
    fish = {"fish1": _swim(seed=2, bouts=9)[0], "fish2": _swim(seed=3, bouts=9)[0]}
    save_coords_as(fish, tmp_path / "pair.h5")
    p = PoseR(tmp_path / "training.yml")
    each = []
    for name, pose in fish.items():
        save_coords_as({name: pose}, tmp_path / f"{name}.h5")
        [result] = p.batch([tmp_path / f"{name}.h5"], checkpoint=decoder)
        each.append(pd.read_csv(result.output_path))

    done = run_poser("batch", "pair.h5", "-w", decoder, "-c", "training.yml", "-o", "a")

    assert done.returncode == 0, done.stdout + done.stderr
    together = pd.read_csv(tmp_path / "a" / "pair_bouts.csv")
    assert set(together["animal"]) == {"fish1", "fish2"}
    assert together.equals(pd.concat(each, ignore_index=True))


def test_batch_says_which_frames_each_label_is_about(decoder, run_poser, tmp_path):
    fish, labels = _swim(seed=2, bouts=9)
    save_coords_as({"ind1": fish}, tmp_path / "new.h5")

    done = run_poser("batch", "new.h5", "-w", decoder, "--output", "results")

    assert done.returncode == 0, done.stdout + done.stderr
    [row] = pd.read_csv(tmp_path / "results" / "batch_manifest.csv").itertuples()
    bouts = pd.read_csv(tmp_path / row.output)
    middles = (bouts["start"] + bouts["end"]) // 2
    assert (bouts["label"] == labels[middles]).mean() > 0.6


def test_batch_keeps_the_first_of_two_recordings_with_one_name(
    decoder, run_poser, tmp_path
):
    for day, bouts in (("day1", 5), ("day2", 9)):
        (tmp_path / day).mkdir()
        fish = _swim(seed=2, bouts=bouts)[0]
        save_coords_as({"ind1": fish}, tmp_path / day / "fish.h5")
    files = [Path("day1", "fish.h5"), Path("day2", "fish.h5")]

    done = run_poser("batch", *files, "-w", decoder, "--output", "results")

    assert "1/2 files processed" in done.stdout
    first, second = pd.read_csv(tmp_path / "results" / "batch_manifest.csv").itertuples()
    assert (first.status, second.status) == ("ok", "error")
    assert "another output folder" in second.error
    last_frame = pd.read_csv(tmp_path / first.output)["end"].max()
    assert last_frame <= 5 * 15  # day 1 has 5 bouts of 15 frames


def test_a_decoder_that_does_not_store_its_shape_labels_a_pose_array(
    decoder, run_poser, tmp_path, data_dir
):
    # Released decoders store neither their shape nor that they learned flipped poses.
    checkpoint = torch.load(decoder, weights_only=False)
    data_cfg = checkpoint["hyper_parameters"]["data_cfg"]
    del data_cfg["mirror_y"]
    checkpoint["hyper_parameters"] = {"data_cfg": data_cfg, "graph_cfg": {"center": 4}}
    torch.save(checkpoint, tmp_path / "released.ckpt")
    fish, labels = _swim(seed=2, bouts=9)
    pose = np.stack([fish[key].T for key in ("x", "y", "ci")])[..., np.newaxis]
    np.save(tmp_path / "new_pose.npy", pose)

    done = run_poser("predict-npy", "new_pose.npy", "--checkpoint", "released.ckpt")

    assert done.returncode == 0, done.stdout + done.stderr
    [saved] = (data_dir / "predictions").glob("new*.csv")
    predictions = pd.read_csv(saved)
    assert list(predictions["frame"]) == list(range(len(labels)))
    assert (predictions["predicted_label"] == labels).mean() > 0.6


def test_recordings_named_with_a_dot_keep_their_own_predictions(
    decoder, run_poser, tmp_path, data_dir
):
    for name, bouts in (("fish.day1", 5), ("fish.day2", 9)):
        fish = _swim(seed=2, bouts=bouts)[0]
        pose = np.stack([fish[key].T for key in ("x", "y", "ci")])[..., np.newaxis]
        np.save(tmp_path / f"{name}_pose.npy", pose)

    for name in ("fish.day1", "fish.day2"):
        done = run_poser("predict-npy", f"{name}_pose.npy", "--checkpoint", decoder)
        assert done.returncode == 0, done.stdout + done.stderr

    saved = data_dir / "predictions"
    assert len(pd.read_csv(saved / "fish.day1_predictions.csv")) == 5 * 15
    assert len(pd.read_csv(saved / "fish.day2_predictions.csv")) == 9 * 15


def test_animals_with_names_that_no_file_can_have_get_their_own_predictions(
    decoder, run_poser, tmp_path, data_dir
):
    # DeepLabCut lets a person call an animal male/1.
    names = ["male/1", "female/2"]
    films = [_swim(seed=seed, bouts=9) for seed in (2, 3)]
    values = np.concatenate(
        [np.stack([fish["x"], fish["y"], fish["ci"]], axis=1) for fish, _ in films]
    )  # (body points of both animals, 3, T)
    columns = pd.MultiIndex.from_product(
        [["model"], names, [f"point{v}" for v in range(V)], ["x", "y", "likelihood"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    table = pd.DataFrame(values.reshape(len(columns), -1).T, columns=columns)
    table.to_hdf(tmp_path / "pair.h5", key="df_with_missing")

    done = run_poser("predict-npy", "pair.h5", "--checkpoint", decoder)

    assert done.returncode == 0, done.stdout + done.stderr
    for name, (_, labels) in zip(("male_1", "female_2"), films):
        saved = data_dir / "predictions" / f"pair_{name}_predictions.npy"
        assert (np.load(saved) == labels).mean() > 0.6


def test_the_memory_setting_works_in_the_inference_panel(
    decoder, viewer, open_panel, qtbot, monkeypatch, tmp_path
):
    monkeypatch.setattr(settings, "inference_batch_size", 4)
    save_coords_as({"ind1": _swim(seed=2, bouts=2)[0]}, tmp_path / "new.h5")
    session = get_session(viewer)
    session.add(tmp_path / "new.h5")
    session.activate(0)
    page = open_panel("inference")._decode_page
    dialog, saved = decode_page.QFileDialog, tmp_path / "labels.npy"
    monkeypatch.setattr(dialog, "getOpenFileName", lambda *a, **k: (str(decoder), ""))
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *a, **k: (str(saved), ""))
    page._browse_button.click()
    qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)
    at_once = []
    page._inference._model.register_forward_pre_hook(
        lambda model, clips: at_once.append(len(clips[0]))
    )

    page._predict_button.click()
    qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)

    assert at_once == [4] * 7 + [2], page._status.toPlainText()  # 30 frames
    assert len(np.load(saved)) == 30

"""A person decodes recordings from the terminal and from Python scripts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from poser import PoseR, TrainingConfig
from poser.core.io import read_classification_h5, save_coords_as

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

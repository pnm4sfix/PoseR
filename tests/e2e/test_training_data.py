"""A person trains a decoder on several labelled recordings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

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


def _save_recording(folder: Path, stem: str, names: list[str], seed: int) -> None:
    """Save what Save Training Data writes, for a session with these names from 0 on."""
    behaviours = np.repeat(["swim", "turn"] * 10, 15)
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

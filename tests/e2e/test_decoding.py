"""A person trains a decoder on labelled recordings, then decodes a new one with it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tables as tb
import yaml

from poser._panels.helpers import decode_page
from poser.core.io import save_coords_as, save_to_h5
from poser.core.session import get_session
from poser.core.settings import settings

V = 9
LEFT, RIGHT = 0, 1


def _film(angles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The pose in image pixels, (C, T, V, M), of a fish with these angles, (T, V)."""
    pose = np.ones((3, *angles.shape, 1), dtype=np.float32)
    pose[0, ..., 0] = 300 + np.cumsum(10 * np.cos(angles), axis=1)
    pose[1, ..., 0] = 300 + np.cumsum(10 * np.sin(angles), axis=1)
    pose[:2] += rng.normal(0, 0.3, pose[:2].shape)
    return pose


def _swim(
    seed: int,
    bouts: int = 20,
    bout_length: int = 15,
    turned: float = np.pi,
    points: int = V,
):
    """A fish filmed while it bends left, then right, and so on, once per bout.

    Args:
        turned: How far from swimming to the right a bout may head, in radians.

    Returns:
        Its pose and one label per frame.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(bouts) % 2, bout_length)
    heading = np.repeat(rng.uniform(-turned, turned, bouts), bout_length)
    bend = np.where(labels == LEFT, -0.2, 0.2)
    angles = heading[:, None] + bend[:, None] * np.arange(points)
    return _film(angles, rng), labels


class _Behaviour(tb.IsDescription):
    """The label table of a bout file."""

    number = tb.Int32Col()
    classification = tb.StringCol(16)
    n_nodes = tb.Int32Col()
    start = tb.Int32Col()
    stop = tb.Int32Col()


def _save_bouts(folder: Path, pose: np.ndarray, labels: np.ndarray, length: int) -> Path:
    """Save a labelled bout file (.h5) with one bout every length frames."""
    bouts = {}
    for number, start in enumerate(range(0, len(labels), length)):
        x, y, ci = pose[:, start : start + length, :, 0].swapaxes(1, 2)
        frames = np.tile(np.arange(start, start + length), (V, 1))
        bouts[number] = {
            "classification": "left" if labels[start] == LEFT else "right",
            "coords": np.stack([frames, y, x], axis=-1).reshape(-1, 3),
            "ci": ci.ravel(),
            "start": start,
            "stop": start + length,
        }
    return Path(save_to_h5({1: bouts}, folder / "rec", V, _Behaviour))


@pytest.fixture
def train(tmp_path, data_dir, run_poser):
    """Train a decoder on a recording with poser train; returns its checkpoint."""

    def run(
        pose: np.ndarray, labels: np.ndarray, config=None, bout_file=None, **data
    ) -> Path:
        # What Save Training Data in the Annotation panel writes.
        np.save(tmp_path / "rec_pose.npy", pose)
        np.save(tmp_path / "rec_labels.npy", labels)
        config = config or {
            "data": {"center_node": 4},
            "model": {"layout": "zebrafish"},
        }
        config["data"].update({"T": 10, "T2": 10, **data})
        config["optimiser"] = {"scheduler": "none"}
        config["trainer"] = {"batch_size": 8, "max_epochs": 2, "accelerator": "cpu"}
        (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(config))
        done = run_poser("train", bout_file or "rec_pose.npy", "--name", "run")
        assert done.returncode == 0, done.stdout + done.stderr
        return data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"

    return run


@pytest.fixture
def decode(tmp_path, viewer, open_panel, qtbot, monkeypatch):
    """Decode a pose in the Inference panel; returns the labels and the status box.

    The labels are those of the first animal.
    """

    def run(checkpoint: Path, pose: np.ndarray) -> tuple[np.ndarray, str]:
        monkeypatch.setattr(settings, "device", "cpu")
        coords = {}
        for number in range(pose.shape[-1]):
            x, y, ci = pose[..., number].swapaxes(1, 2)
            coords[f"ind{number + 1}"] = {"x": x, "y": y, "ci": ci}
        pose_file = tmp_path / "new.h5"
        save_coords_as(coords, pose_file)
        data = open_panel("data")
        get_session(viewer).add(pose_file)
        data._refresh_table()
        data._session_list.setCurrentRow(0)
        data._on_activate()

        page = open_panel("inference")._decode_page
        suggested = str(tmp_path / "new_predictions.npy")
        monkeypatch.setattr(
            decode_page.QFileDialog,
            "getOpenFileName",
            lambda *args, **kwargs: (str(checkpoint), ""),
        )
        monkeypatch.setattr(
            decode_page.QFileDialog,
            "getSaveFileName",
            lambda *args, **kwargs: (suggested, ""),
        )
        page._browse_button.click()
        qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)
        page._predict_button.click()
        qtbot.waitUntil(page._predict_button.isEnabled, timeout=60_000)
        status = page._status.toPlainText()
        outputs = sorted(tmp_path.glob("new*_predictions.npy"))
        assert outputs, status
        return np.load(outputs[0]), status

    return run


def test_left_and_right_turns_keep_their_side(train, decode):
    checkpoint = train(*_swim(seed=1))
    pose, labels = _swim(seed=2, bouts=8)

    predictions, status = decode(checkpoint, pose)

    assert (predictions == labels).mean() > 0.6
    assert "Warning" not in status


def test_a_clip_length_below_the_padded_length_is_used_for_decoding(train, decode):
    # Clips of 30 frames would show a decoder mostly the bouts on either side.
    checkpoint = train(*_swim(seed=1), T=10, T2=30)
    pose, labels = _swim(seed=2, bouts=8)

    predictions, _ = decode(checkpoint, pose)

    assert (predictions == labels).mean() > 0.7


def test_a_decoder_can_learn_directions_with_alignment_switched_off(train, decode):
    # Alignment turns every fish to face the same way, so it has to be off to tell
    # a fish that swims to the right (0) from one that swims down (1).
    def swim(labels: np.ndarray) -> np.ndarray:
        angles = np.repeat(labels[:, None] * np.pi / 2, V, axis=1)
        return _film(angles, np.random.default_rng(3))

    labels = np.repeat(np.arange(20) % 2, 15)
    checkpoint = train(swim(labels), labels, align_data=False)
    new_labels = np.repeat([0, 1], 60)

    predictions, _ = decode(checkpoint, swim(new_labels))

    assert (predictions == new_labels).mean() > 0.8


def test_the_starter_config_decodes_animals_that_face_any_way(
    train, decode, run_poser, tmp_path
):
    done = run_poser("init", "--species", "zebrafish", "--classes", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    config = yaml.safe_load((tmp_path / "decoder_config.yml").read_text())
    # Trained on a fish that heads to the right, then shown one that heads anywhere.
    checkpoint = train(*_swim(seed=1, turned=0.2), config)
    pose, labels = _swim(seed=2, bouts=8)

    predictions, _ = decode(checkpoint, pose)

    assert (predictions == labels).mean() > 0.6


def test_two_animals_in_one_recording_get_their_own_labels(
    train, decode, open_panel, tmp_path
):
    checkpoint = train(*_swim(seed=1))
    first, labels = _swim(seed=2, bouts=8)
    # Filmed with a second animal that turns the other way at every moment.
    second = _swim(seed=3, bouts=9)[0][:, 15:]
    ethogram = open_panel("ethogram")

    of_first, status = decode(checkpoint, np.concatenate([first, second], axis=-1))
    of_second = np.load(tmp_path / "new_ind2_predictions.npy")

    assert (of_first == labels).mean() > 0.6
    assert (of_second == 1 - labels).mean() > 0.6
    np.testing.assert_array_equal(ethogram._predictions, of_first)
    assert "panels show ind1, the first animal of the file" in status


def test_a_decoder_of_a_skeleton_with_seven_points_opens_and_decodes(train, decode):
    # No named layout has 7 points, so training uses the default one, "auto".
    config = {"data": {"center_node": 3}, "model": {}}
    checkpoint = train(*_swim(seed=1, points=7), config)
    pose, labels = _swim(seed=2, bouts=8, points=7)

    predictions, _ = decode(checkpoint, pose)

    assert (predictions == labels).mean() > 0.6


def test_a_decoder_trained_on_x_and_y_only_decodes(train, decode, tmp_path):
    recording = _swim(seed=1, bouts=200)
    config = {
        "data": {"center_node": 4, "C": 2},
        "model": {},
        "behaviour_schema": {"labels": {LEFT: "left", RIGHT: "right"}},
    }
    checkpoint = train(
        *recording, config, bout_file=_save_bouts(tmp_path, *recording, length=15)
    )
    pose, labels = _swim(seed=2, bouts=8)

    predictions, _ = decode(checkpoint, pose)

    assert (predictions == labels).mean() > 0.6


def test_frames_without_the_animal_do_not_ruin_a_decoder(train, decode):
    pose, labels = _swim(seed=1)
    pose[:, 100:103] = np.nan  # what pose estimation leaves where it finds no animal
    checkpoint = train(pose, labels)
    new, new_labels = _swim(seed=2, bouts=8)
    new[:, 50] = np.nan

    predictions, _ = decode(checkpoint, new)

    assert (predictions == new_labels).mean() > 0.6


def test_a_training_without_a_usable_loss_ends_with_an_error(run_poser, tmp_path):
    pose, labels = _swim(seed=1)
    np.save(tmp_path / "rec_pose.npy", pose)
    np.save(tmp_path / "rec_labels.npy", labels)
    config = {
        "data": {"T": 10, "T2": 10},
        "optimiser": {"learning_rate": 1e30, "scheduler": "none"},  # far too high
        "trainer": {"accelerator": "cpu"},
    }
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(config))

    done = run_poser("train", "rec_pose.npy", "--epochs", "1")

    assert done.returncode == 1, done.stdout + done.stderr
    assert "Training complete" not in done.stdout
    assert "lower learning_rate" in " ".join(done.stdout.split())

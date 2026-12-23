"""A person changes the training settings in the config and trains with poser train."""

from __future__ import annotations

import csv
import re

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from poser.api import PoseR
from poser.cli.main import app
from poser.core.inference import Inference
from poser.core.io import save_coords_as

V = 9
COMMON, RARE = 0, 1


def _swim(seed: int, labels: np.ndarray, bend: float) -> np.ndarray:
    """The pose, (C, T, V, M), of a fish that bends its body in frames labelled 1.

    Args:
        bend: The angle from one body point to the next in those frames, in radians.
    """
    rng = np.random.default_rng(seed)
    angles = bend * (labels == RARE)[:, None] * np.arange(V)
    pose = np.ones((3, len(labels), V, 1), dtype=np.float32)
    pose[0, ..., 0] = 300 + np.cumsum(10 * np.cos(angles), axis=1)
    pose[1, ..., 0] = 300 + np.cumsum(10 * np.sin(angles), axis=1)
    pose[:2] += rng.normal(0, 1, pose[:2].shape)
    return pose


@pytest.fixture
def train(tmp_path, run_poser):
    """Run poser train on a recording with the settings of a config."""

    def run(pose: np.ndarray, labels: np.ndarray, **config):
        np.save(tmp_path / "rec_pose.npy", pose)
        np.save(tmp_path / "rec_labels.npy", labels)
        config["data"] = {
            "T": 10,
            "T2": 10,
            "center_node": 4,
            "head_node": 0,
            **config.get("data", {}),
        }
        config["trainer"] = {
            "batch_size": 8,
            "max_epochs": 1,
            "accelerator": "cpu",
            **config.get("trainer", {}),
        }
        (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(config))
        return run_poser("train", "rec_pose.npy")

    return run


@pytest.fixture
def decode(tmp_path, data_dir):
    """Decode a recording with the trained decoder; returns one label per frame."""

    def run(pose: np.ndarray) -> np.ndarray:
        recording, labels = tmp_path / "new_pose.npy", tmp_path / "new.npy"
        np.save(recording, pose)
        checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
        command = ["predict-npy", recording, "-w", checkpoint, "-o", labels, "-d", "cpu"]
        done = CliRunner().invoke(app, list(map(str, command)))
        assert done.exit_code == 0, done.output
        return np.load(labels)

    return run


def test_a_large_class_weight_makes_the_decoder_look_for_that_behaviour(train, decode):
    labels = np.repeat(np.arange(20) % 10 == 5, 15).astype(int)  # rare: 30 of 300 frames
    done = train(
        _swim(1, labels, bend=0.03),
        labels,
        trainer={
            "class_weights": [1.0, 100.0],
            "weighted_random_sampler": False,
            "batch_size": 32,
            "max_epochs": 2,
        },
        optimiser={"scheduler": "none"},
    )
    assert done.returncode == 0, done.stdout + done.stderr

    found = decode(_swim(2, labels, bend=0.03))

    # Without weights a decoder of so few epochs calls every frame common.
    assert (found[labels == RARE] == RARE).mean() > 0.5


def test_a_wrong_number_of_class_weights_is_explained(train):
    labels = np.arange(40) % 2

    done = train(_swim(1, labels, bend=0.2), labels, trainer={"class_weights": [5.0]})

    assert done.returncode == 1, done.stdout + done.stderr
    assert "Give one weight per class" in " ".join(done.stdout.split())


def test_a_recording_with_unlabelled_frames_trains_without_the_sampler(train, decode):
    behaviour = np.repeat(np.arange(24) % 2, 15)
    labels = np.where(np.arange(24).repeat(15) < 16, -1, behaviour)  # 240 of 360 frames

    done = train(
        _swim(1, behaviour, bend=0.2),
        labels,
        trainer={"weighted_random_sampler": False, "max_epochs": 3},
        optimiser={"scheduler": "none"},
    )
    assert done.returncode == 0, done.stdout + done.stderr

    assert (decode(_swim(2, behaviour, bend=0.2)) == behaviour).mean() > 0.6


def test_a_decoder_tells_sizes_apart_when_the_config_keeps_the_size(train, decode):
    # Clips are scaled by 0 to 3 unless the config says otherwise, and an animal
    # of twice the size then looks like any other.
    large = np.repeat(np.arange(20) % 2, 15)
    settings = {"rotate_max_deg": 5, "jitter_sigma": 0.5, "scale_range": [0.95, 1.05]}

    def film(seed: int) -> np.ndarray:
        pose = _swim(seed, large, bend=0)
        pose[:2] *= (1 + large)[:, None, None]
        return pose

    done = train(
        film(1),
        large,
        trainer={"max_epochs": 3},
        optimiser={"scheduler": "none"},
        augmentation=settings,
    )
    assert done.returncode == 0, done.stdout + done.stderr

    assert (decode(film(2)) == large).mean() > 0.8


@pytest.mark.parametrize(
    ("scheduler", "last_rate"),
    [("step", 1e-5), ("reduce_on_plateau", 1e-3)],  # 3 epochs are no plateau yet
)
def test_the_learning_rate_follows_the_chosen_scheduler(
    train, data_dir, scheduler, last_rate
):
    labels = np.arange(40) % 2

    done = train(
        _swim(1, labels, bend=0.2),
        labels,
        trainer={"max_epochs": 3},
        optimiser={"scheduler": scheduler, "learning_rate": 1e-3},
    )
    assert done.returncode == 0, done.stdout + done.stderr

    checkpoint = torch.load(
        data_dir / "runs" / "run" / "checkpoints" / "last.ckpt", weights_only=False
    )
    [group] = checkpoint["optimizer_states"][0]["param_groups"]
    assert group["lr"] == pytest.approx(last_rate)


def test_a_clip_length_worked_out_as_zero_is_explained(train):
    labels = np.arange(40) % 2

    def train_on_windows(denominator: float):
        data = {"T_method": "window", "fps": 25, "denominator": denominator}
        return train(_swim(1, labels, bend=0.2), labels, data=data)

    refused = train_on_windows(100)
    assert refused.returncode != 0
    assert "Set fps to the frame rate of the video" in " ".join(refused.stderr.split())

    accepted = train_on_windows(5)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr


def test_points_with_a_low_confidence_do_not_ruin_a_decoder(train):
    labels = np.arange(40) % 2
    pose = _swim(1, labels, bend=0.2)
    # Where the tracker lost a point it wrote an impossible place. Trained on, that
    # ends in a loss that is not a number.
    pose[:, 20:30, 6] = np.array([3e38, 3e38, 0.1])[:, None, None]

    done = train(pose, labels, data={"confidence_threshold": 0.6})

    assert done.returncode == 0, done.stdout + done.stderr


def test_batch_leaves_out_bouts_that_were_tracked_badly(train, data_dir, tmp_path):
    labels = np.arange(40) % 2
    done = train(
        _swim(1, labels, bend=0.2), labels, data={"confidence_threshold": 0.6}
    )
    assert done.returncode == 0, done.stdout + done.stderr
    frames = np.arange(300)
    moves = np.isin(frames // 25, [3, 8]) * np.sin(frames) * np.arange(1, V + 1)[:, None]
    for name, confidence in {"seen": 0.9, "unseen": 0.1}.items():
        coords = {"x": moves, "y": moves[:, ::-1], "ci": np.full_like(moves, confidence)}
        save_coords_as({"ind1": coords}, tmp_path / f"{name}.h5")

    decoder = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    command = ["batch", tmp_path / "seen.h5", tmp_path / "unseen.h5", "-w", decoder]
    command += ["-c", tmp_path / "decoder_config.yml", "-o", tmp_path / "decoded"]
    done = CliRunner().invoke(app, list(map(str, command)))

    assert done.exit_code == 0, done.output
    with open(tmp_path / "decoded" / "batch_manifest.csv", newline="") as file:
        seen, unseen = csv.DictReader(file)
    assert (seen["status"], unseen["status"]) == ("ok", "ok")
    assert seen["output"] and not unseen["output"]  # without bouts there is no file


def test_a_config_that_asks_for_interpolation_is_told_what_to_use(train):
    labels = np.arange(40) % 2

    done = train(_swim(1, labels, bend=0.2), labels, data={"T_method": "interpolate"})

    assert done.returncode != 0
    assert "which gives the same clips" in " ".join(done.stderr.split())


def test_the_same_command_trains_the_same_decoder_again(train):
    labels = np.arange(40) % 2

    def numbers_of_every_epoch() -> list[float]:
        done = train(_swim(1, labels, bend=0.2), labels, trainer={"max_epochs": 2})
        assert done.returncode == 0, done.stdout + done.stderr
        epochs = [line for line in done.stdout.splitlines() if line.startswith("Epoch")]
        assert len(epochs) == 2
        return [float(n) for line in epochs for n in re.findall(r"=(\S+)", line)]

    first = numbers_of_every_epoch()

    # Another first draw of the weights changes the losses by far more than this.
    assert numbers_of_every_epoch() == pytest.approx(first, abs=1e-3)


def test_a_decoder_is_trained_on_a_skeleton_file_of_the_project(
    train, data_dir, tmp_path
):
    skeleton = {
        "name": "my_fish",
        "num_nodes": 7,
        "edges": [[node, node + 1] for node in range(6)],
        "center_node": 3,
        "head_node": 0,
    }
    (tmp_path / "my_fish.yaml").write_text(yaml.safe_dump(skeleton))
    labels = np.arange(400) // 20 % 2
    pose = _swim(1, labels, bend=0.2)[:, :, :7]

    done = train(pose, labels, model={"layout": "my_fish"}, trainer={"max_epochs": 3})
    assert done.returncode == 0, done.stdout + done.stderr

    # What the Inference panel does. It is not told about the skeleton file.
    inference = Inference()
    checkpoint = data_dir / "runs" / "run" / "checkpoints" / "last.ckpt"
    inference.model_load(checkpoint, torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")
    inference.input_adapt()
    found = np.concatenate(list(inference.iter_predictions()))
    assert (found == labels).mean() > 0.8


def test_a_script_trains_on_a_skeleton_file_of_the_project(
    tmp_path, data_dir, monkeypatch
):
    monkeypatch.setenv("POSER_DATA_DIR", str(data_dir))
    (tmp_path / "my_worm.yaml").write_text(
        "name: my_worm\nnum_nodes: 5\nedges: [[0, 1], [1, 2], [2, 3], [3, 4]]"
    )
    (tmp_path / "decoder_config.yml").write_text(
        "data: {T: 10, T2: 10}\nmodel: {layout: my_worm}\ntrainer: {accelerator: cpu}"
    )
    labels = np.arange(40) % 2
    np.save(tmp_path / "rec_pose.npy", _swim(1, labels, bend=0.2)[:, :, :5])
    np.save(tmp_path / "rec_labels.npy", labels)

    PoseR(tmp_path / "decoder_config.yml").train([tmp_path / "rec_pose.npy"], epochs=1)

    assert (data_dir / "runs" / "run" / "checkpoints" / "last.ckpt").is_file()


def test_a_skeleton_file_is_checked_and_corrected_before_training(run_poser, tmp_path):
    skeleton = tmp_path / "my_fish.yaml"

    skeleton.write_text("name: my_fish\nnum_nodes: 3\nedges: [[1, 2], [2, 3]]")
    counted_from_one = run_poser("skeleton", "validate", "my_fish.yaml")
    skeleton.write_text("name: my_fish\nnum_nodes: 3\nedges: [[0, 1], [1, 2]]")
    corrected = run_poser("skeleton", "validate", "my_fish.yaml")

    assert counted_from_one.returncode == 1
    assert "Edge 1 (2, 3) references invalid node" in counted_from_one.stdout
    assert corrected.returncode == 0, corrected.stdout + corrected.stderr
    assert "Valid skeleton: my_fish" in corrected.stdout

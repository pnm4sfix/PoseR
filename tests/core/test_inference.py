"""Tests for poser.core.inference."""

from __future__ import annotations

import csv

import numpy as np
import pytest
import torch

from poser.core.inference import Inference, decoder_settings, predictions_file_name
from poser.core.io import save_coords_as
from poser.core.schemas.training import DataConfig, TrainingConfig
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18


def _checkpoint(num_nodes: int = 9, in_channels: int = 3, **data) -> dict:
    """An untrained decoder's checkpoint, as poser train stores it."""
    config = TrainingConfig(
        data=data, model={"num_nodes": num_nodes, "in_channels": in_channels}
    )
    model = ST_GCN_18.from_training_config(config)
    stored = {key: value for key, value in model.hparams.items() if key != "hparams"}
    return {
        "state_dict": model.state_dict(),
        "hyper_parameters": stored,
        "pytorch-lightning_version": "2.6.0",
    }


def _messages(checkpoint: dict, tmp_path) -> list[str]:
    """What the user is told when checkpoint decodes a recording."""
    torch.save(checkpoint, tmp_path / "best.ckpt")
    np.save(tmp_path / "rec_pose.npy", np.random.default_rng(0).random((3, 30, 9, 1)))
    inference = Inference()
    inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")
    return inference.input_adapt()

from .conftest import T, V


@pytest.mark.parametrize(
    ("pose_path", "name"),
    [
        ("videos/rec_DLC.h5", "rec_DLC_predictions.npy"),
        ("training/rec_pose.npy", "rec_predictions.npy"),
        (
            "pose/test_video.avi_poser_coords.h5",
            "test_video.avi_poser_coords_predictions.npy",
        ),
    ],
)
def test_predictions_are_named_after_the_pose_file(pose_path, name):
    assert predictions_file_name(pose_path) == name


def test_predictions_save_writes_where_it_is_told(tmp_path):
    # They used to go beside the pose file, under a name nobody could change.
    predictions = np.array([0, 2, 1])

    saved = Inference().predictions_save(predictions, tmp_path / "fish1.npy")

    assert saved == tmp_path / "fish1.npy"
    np.testing.assert_array_equal(np.load(saved), predictions)
    with open(tmp_path / "fish1.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows == [["frame", "predicted_label"], ["0", "0"], ["1", "2"], ["2", "1"]]


def test_predictions_save_keeps_a_name_without_npy(tmp_path):
    # np.save given a path would add .npy, leaving the returned path wrong.
    saved = Inference().predictions_save(np.array([1]), tmp_path / "fish1")

    assert saved.is_file()


def test_input_load_reads_a_sleap_export_no_panel_has_opened(sleap_h5, xy_ci):
    # The session batch failed on every SLEAP file that was not activated first.
    inference = Inference()

    assert inference.input_load(sleap_h5) == "SLEAP"

    assert inference.individuals == ["ind1", "ind2"]
    assert inference._pose.shape == (3, T, V, 1)  # the first animal is selected
    np.testing.assert_allclose(
        inference._pose[..., 0], np.stack(xy_ci).swapaxes(1, 2), rtol=1e-6
    )


def test_a_new_decoder_says_that_it_learned_flipped_poses():
    checkpoint = _checkpoint()

    assert checkpoint["hyper_parameters"]["data_cfg"]["mirror_y"] is True
    assert decoder_settings(checkpoint)["mirror_y"] is True


def test_a_stored_mirror_y_is_used():
    checkpoint = _checkpoint()
    checkpoint["hyper_parameters"]["data_cfg"]["mirror_y"] = False

    assert decoder_settings(checkpoint)["mirror_y"] is False


def test_a_decoder_of_an_earlier_version_is_reported(tmp_path):
    # It stored nothing about the flip, and one trained on *_pose.npy files
    # learned left and right the other way round.
    checkpoint = _checkpoint()
    del checkpoint["hyper_parameters"]["data_cfg"]["mirror_y"]

    [message] = _messages(checkpoint, tmp_path)

    assert "best.ckpt was trained by an earlier version" in message
    assert "train it again" in message


def test_new_and_released_decoders_are_not_reported(tmp_path):
    new, released = _checkpoint(), _checkpoint()
    # Released decoders come from the original training code, which stored the
    # same data settings but no graph size.
    del released["hyper_parameters"]["data_cfg"]["mirror_y"]
    released["hyper_parameters"]["graph_cfg"] = {"layout": "zebrafish", "center": 5}

    assert _messages(new, tmp_path) == []
    assert _messages(released, tmp_path) == []


def test_each_frame_is_decoded_from_as_many_frames_as_in_training(tmp_path):
    # The window had T2 frames, the padded length, whatever T said.
    torch.save(_checkpoint(T=10, T2=40, transforms=["pad"]), tmp_path / "best.ckpt")
    pose = np.ones((3, 100, 9, 1))
    pose[0] = np.arange(100)[:, None, None]  # x tells the frame
    np.save(tmp_path / "rec_pose.npy", pose)
    inference = Inference()

    settings = inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")
    window = inference._windows()[50][0]

    assert (settings["T"], settings["T2"]) == (10, 40)
    assert window[0, :, 0, 0].tolist() == list(range(45, 55)) * 4


def test_a_decoder_that_stored_no_clip_length_gets_its_padded_length():
    checkpoint = _checkpoint(T=10, T2=40)
    del checkpoint["hyper_parameters"]["data_cfg"]["T"]

    assert decoder_settings(checkpoint)["T"] == 40


@pytest.mark.parametrize(
    ("config", "clip_length"),
    [({"T": 10, "T2": 40}, 10), ({"T2": 40}, 100), ({"fps": 330}, 40)],
)
def test_a_config_gives_the_clip_length_that_the_decoder_does_not_store(
    tmp_path, config, clip_length
):
    # Earlier versions of poser train stored only the padded length.
    checkpoint = _checkpoint(T=10, T2=40)
    del checkpoint["hyper_parameters"]["data_cfg"]["T"]
    torch.save(checkpoint, tmp_path / "best.ckpt")

    settings = Inference().model_load(
        tmp_path / "best.ckpt", torch.device("cpu"), DataConfig(**config)
    )

    assert (settings["T"], settings["T2"]) == (clip_length, 40)


@pytest.mark.parametrize(
    ("data", "steps"),
    [
        ({}, ["center", "align", "pad"]),
        ({"align_data": False}, ["center", "pad"]),
        ({"center_data": False}, ["align", "pad"]),
    ],
)
def test_decoding_repeats_the_steps_of_training(data, steps):
    # The switches were not stored, so every pose was centred and turned.
    assert decoder_settings(_checkpoint(**data))["transform"] == steps


def _clips(coords: dict, name: str, tmp_path) -> np.ndarray:
    """What the decoder is given for each frame of one animal of a recording."""
    save_coords_as(coords, tmp_path / "rec.h5")
    inference = Inference()
    inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec.h5")
    assert inference.individuals == list(coords)
    inference.individual_select(name)
    return np.stack([clip.numpy() for clip, _ in inference._windows()])


def test_each_animal_is_decoded_as_if_it_were_alone(tmp_path):
    # Their scores were averaged into one label per frame that fitted neither.
    torch.save(_checkpoint(T=10, T2=10), tmp_path / "best.ckpt")
    rng = np.random.default_rng(0)
    coords = {
        name: {key: rng.random((9, 30), dtype=np.float32) for key in ("x", "y", "ci")}
        for name in ("fish1", "fish2")
    }

    for name in coords:
        alone = _clips({name: coords[name]}, name, tmp_path)
        np.testing.assert_array_equal(_clips(coords, name, tmp_path), alone)


def test_animals_of_a_training_pose_file_are_numbered(tmp_path):
    np.save(tmp_path / "rec_pose.npy", np.zeros((3, 30, 9, 2)))
    inference = Inference()

    assert inference.input_load(tmp_path / "rec_pose.npy") == "*_pose.npy"

    assert inference.individuals == ["ind1", "ind2"]


def test_a_decoder_of_a_skeleton_without_a_named_layout_opens(tmp_path):
    # Training with the default settings makes such decoders, 7 points for example.
    checkpoint = _checkpoint(num_nodes=7)
    torch.save(checkpoint, tmp_path / "best.ckpt")
    np.save(tmp_path / "rec_pose.npy", np.random.default_rng(0).random((3, 30, 7, 1)))
    inference = Inference()

    inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")

    trained, loaded = checkpoint["state_dict"], inference._model.state_dict()
    torch.testing.assert_close(loaded["A"], trained["A"])
    assert len(np.concatenate(list(inference.iter_predictions()))) == 30


def test_a_decoder_trained_on_x_and_y_only_gets_no_confidence(tmp_path):
    # The pose always has three channels, which such a decoder cannot take.
    torch.save(_checkpoint(in_channels=2, C=2), tmp_path / "best.ckpt")
    np.save(tmp_path / "rec_pose.npy", np.random.default_rng(0).random((3, 30, 9, 1)))
    inference = Inference()
    inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")

    assert inference.input_adapt() == []
    assert len(np.concatenate(list(inference.iter_predictions()))) == 30


def test_a_decoder_of_another_skeleton_is_refused_in_plain_words(tmp_path):
    # The comparison with the training data failed first, on array shapes.
    torch.save(_checkpoint(num_nodes=7), tmp_path / "best.ckpt")
    np.save(tmp_path / "rec_pose.npy", np.random.default_rng(0).random((3, 30, 9, 1)))
    inference = Inference()
    inference.model_load(tmp_path / "best.ckpt", torch.device("cpu"))
    inference.input_load(tmp_path / "rec_pose.npy")

    with pytest.raises(ValueError, match="has 9 body points, but best.ckpt was tr"):
        inference.input_adapt()

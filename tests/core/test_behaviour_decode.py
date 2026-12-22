"""Tests for poser.core.behaviour_decode."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
import torch

from poser.core import behaviour_decode
from poser.core.behaviour_decode import _points_from_coords, decode_behaviours
from poser.core.io import save_coords_to_h5
from poser.core.schemas.training import TrainingConfig
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18

V = 3
T = 4
CENTER_NODE = 2


def _identity_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Arrays whose values encode node.frame, so row order is readable."""
    y = np.array([[v + f / 10 for f in range(T)] for v in range(V)])
    return y.copy(), y.copy()


def test_rows_are_node_major():
    # orthogonal_variance does points.reshape(n_nodes, -1, 3), so the first T
    # rows must all belong to node 0.
    x, y = _identity_arrays()
    points = _points_from_coords(x, y, V, T)
    node_of_row = [int(value) for value in points[:, 1]]
    assert node_of_row == [0] * T + [1] * T + [2] * T


def test_frame_column_matches_the_coordinates_beside_it():
    # This is the defect the transpose caused: the frame label and the
    # coordinate on the same row came from different frames.
    x, y = _identity_arrays()
    points = _points_from_coords(x, y, V, T)
    for frame_label, y_value in zip(points[:, 0], points[:, 1]):
        assert round((y_value % 1) * 10) == int(frame_label)


def test_shape_and_column_order():
    x, y = _identity_arrays()
    points = _points_from_coords(x, y, V, T)
    assert points.shape == (V * T, 3)
    # columns are (frame, y, x)
    np.testing.assert_allclose(points[:, 1], y.reshape(-1))
    np.testing.assert_allclose(points[:, 2], x.reshape(-1))


def test_one_node_trajectory_is_contiguous_after_reshape():
    x, y = _identity_arrays()
    points = _points_from_coords(x, y, V, T)
    blocks = points.reshape(V, T, 3)
    for node in range(V):
        assert [int(v) for v in blocks[node, :, 1]] == [node] * T


def _checkpoint(tmp_path, stores_settings: bool = True, **data) -> str:
    """Save an untrained decoder for five body points, as poser train stores it."""
    config = TrainingConfig(data=data, model={"num_nodes": 5})
    model = ST_GCN_18.from_training_config(config)
    stored = {key: value for key, value in model.hparams.items() if key != "hparams"}
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": stored if stores_settings else {},
        "pytorch-lightning_version": "2.6.0",
    }
    torch.save(checkpoint, tmp_path / "best.ckpt")
    return str(tmp_path / "best.ckpt")


def _decode(tmp_path, monkeypatch, xy_ci, checkpoint, config=None) -> dict:
    """Decode one fixed bout and return what bout detection and the decoder got.

    Returns:
        fps and center_node as bout detection got them, and clips, the
        (N, C, T2, V, M) tensor the decoder got.
    """
    x, y, ci = xy_ci
    # Offset so the animal sits well away from the image origin.
    pose_path = save_coords_to_h5(
        {"ind1": {"x": x + 100, "y": y + 50, "ci": ci}}, tmp_path / "recording"
    )
    seen = {}

    def detect(points, center_node, fps, **kwargs):
        seen.update(center_node=center_node, fps=fps)
        return ([(5, 15)],)

    def forward(self, clips):
        seen["clips"] = clips
        return torch.zeros(len(clips), 2)

    monkeypatch.setattr(behaviour_decode, "orthogonal_variance", detect)
    monkeypatch.setattr(ST_GCN_18, "forward", forward)
    decode_behaviours(pose_path, checkpoint, config, str(tmp_path), device="cpu")
    return seen


def test_classifier_input_is_centred_on_the_centre_node(tmp_path, monkeypatch, xy_ci):
    # Absolute image coordinates used to reach the classifier, which is
    # trained on bouts with the centre node at the origin.
    checkpoint = _checkpoint(tmp_path, T=10, T2=10, center_node=CENTER_NODE)
    clips = _decode(tmp_path, monkeypatch, xy_ci, checkpoint)["clips"]
    np.testing.assert_allclose(clips[:, :2, :, CENTER_NODE], 0, atol=1e-9)


def test_center_data_false_leaves_coordinates_absolute(tmp_path, monkeypatch, xy_ci):
    checkpoint = _checkpoint(tmp_path, T=10, T2=10, center_data=False)
    clips = _decode(tmp_path, monkeypatch, xy_ci, checkpoint)["clips"]
    distance_from_origin = np.linalg.norm(clips[:, :2, :, CENTER_NODE], axis=1)
    assert distance_from_origin.min() > 50


def test_missing_centre_detection_does_not_blank_its_frame(
    tmp_path, monkeypatch, xy_ci
):
    # NaN marks a missing detection. Subtracting a NaN centre would spread it
    # to every node of that frame.
    x, y, ci = xy_ci
    x = x.copy()
    x[CENTER_NODE, 7] = np.nan
    checkpoint = _checkpoint(tmp_path, T=10, T2=10, center_node=CENTER_NODE)
    clips = _decode(tmp_path, monkeypatch, (x, y, ci), checkpoint)["clips"]
    assert not torch.isnan(clips).any()


def test_a_missing_frame_reaches_the_classifier_as_zero(tmp_path, monkeypatch, xy_ci):
    # Its confidence stayed NaN, which made the bout class 0 whatever it showed.
    values = [value.copy() for value in xy_ci]
    for value in values:
        value[:, 7] = np.nan
    checkpoint = _checkpoint(tmp_path, T=10, T2=10, center_data=False)
    clips = _decode(tmp_path, monkeypatch, values, checkpoint)["clips"]
    assert not torch.isnan(clips).any()


def test_a_point_below_the_confidence_threshold_reaches_the_classifier_as_zero(
    tmp_path, monkeypatch, xy_ci
):
    x, y, ci = xy_ci
    ci = ci.copy()
    ci[0, 7] = 0.3
    checkpoint = _checkpoint(tmp_path, T=10, T2=10, center_data=False)
    arguments = tmp_path, monkeypatch, (x, y, ci), checkpoint
    config = TrainingConfig(data={"confidence_threshold": 0.5})

    kept = _decode(*arguments)["clips"]
    masked = _decode(*arguments, config)["clips"]

    assert (kept[:, :2] == 0).sum() == 0
    assert (masked[:, :2] == 0).sum() == 2  # x and y of that point


@pytest.mark.parametrize(("threshold", "decoded"), [(None, 2), (0.5, 1), (0.95, 0)])
def test_bouts_with_a_median_confidence_below_the_threshold_are_dropped(
    tmp_path, threshold, decoded
):
    # The animal moves twice: once it is tracked well, once badly.
    frames = np.arange(400)
    burst = np.isin(frames // 50, [2, 6]) * np.sin(frames)
    nodes = np.arange(1, 6)[:, None]
    ci = np.where(frames < 200, 0.9, 0.2) * np.ones((5, 1))
    pose_path = save_coords_to_h5(
        {"ind1": {"x": 100 + nodes * burst, "y": nodes * burst[::-1], "ci": ci}},
        tmp_path / "recording",
    )
    data = {} if threshold is None else {"confidence_threshold": threshold}

    path = decode_behaviours(
        pose_path,
        _checkpoint(tmp_path, T=10, T2=10),
        TrainingConfig(data=data),
        str(tmp_path),
        device="cpu",
    )

    assert (len(pd.read_csv(path)) if path else 0) == decoded


def test_the_settings_of_the_decoder_win_over_the_config(tmp_path, monkeypatch, xy_ci):
    # Only the config was read, so without one every label could be wrong.
    decoder = {"T": 10, "T2": 16, "center_node": CENTER_NODE, "align_data": False}
    checkpoint = _checkpoint(tmp_path, **decoder)
    config = TrainingConfig(data={"T": 4, "T2": 8, "center_node": 0})

    seen = _decode(tmp_path, monkeypatch, xy_ci, checkpoint, config)

    x, y, _ = xy_ci
    assert seen["center_node"] == CENTER_NODE
    assert seen["clips"].shape == (1, 3, 16, 5, 1)
    x, y = x - x[CENTER_NODE], y - y[CENTER_NODE]
    expected = np.stack([x, -y])[:, :, 5:15].swapaxes(1, 2)
    np.testing.assert_allclose(seen["clips"][0, :2, :10, :, 0], expected, atol=1e-4)


def test_a_decoder_that_stores_no_settings_gets_those_of_the_config(
    tmp_path, monkeypatch, xy_ci, caplog
):
    # Several published decoders store none.
    checkpoint = _checkpoint(tmp_path, stores_settings=False)
    config = TrainingConfig(data={"T": 4, "T2": 8, "center_node": CENTER_NODE})

    seen = _decode(tmp_path, monkeypatch, xy_ci, checkpoint, config)

    assert seen["center_node"] == CENTER_NODE
    assert seen["clips"].shape == (1, 3, 8, 5, 1)
    assert "best.ckpt stores no data_cfg, so the config's settings" in caplog.text


@pytest.mark.parametrize(
    ("in_config", "in_decoder", "used"),
    [({"fps": 60}, {"fps": 330}, 60), ({}, {"fps": 330}, 330), ({}, {}, 25)],
)
def test_fps_comes_from_the_config_or_else_the_decoder(
    tmp_path, monkeypatch, xy_ci, caplog, in_config, in_decoder, used
):
    caplog.set_level(logging.WARNING)
    checkpoint = _checkpoint(tmp_path, **in_decoder)
    config = TrainingConfig(data=in_config)

    seen = _decode(tmp_path, monkeypatch, xy_ci, checkpoint, config)

    assert seen["fps"] == used
    assert ("Assuming 25 frames per second" in caplog.text) == (used == 25)


def test_an_individual_that_does_not_fit_the_decoder_is_left_out(
    tmp_path, monkeypatch, xy_ci, caplog
):
    # It stopped the whole file. DeepLabCut writes such individuals, called "single".
    x, y, ci = xy_ci
    mouse = {"x": x, "y": y, "ci": ci}
    single = {"x": x[:1], "y": y[:1], "ci": ci[:1]}
    pose_paths = [
        save_coords_to_h5({"single": single, "mouse": mouse}, tmp_path / "both"),
        save_coords_to_h5({"single": single}, tmp_path / "alone"),
    ]
    checkpoint = _checkpoint(tmp_path, T=10, T2=10)
    monkeypatch.setattr(
        behaviour_decode, "orthogonal_variance", lambda *args, **kwargs: ([(5, 15)],)
    )

    saved = decode_behaviours(pose_paths[0], checkpoint, None, str(tmp_path), "cpu")

    assert list(pd.read_csv(saved)["animal"]) == ["mouse"]
    assert "single is left out. The pose has 1 body points" in caplog.text
    with pytest.raises(ValueError, match="The pose has 1 body points"):
        decode_behaviours(pose_paths[1], checkpoint, None, str(tmp_path), "cpu")


@pytest.mark.parametrize("names", [None, {0: "forward", 1: "turn"}])
def test_the_bouts_of_every_animal_are_saved_with_their_frames(
    tmp_path, monkeypatch, xy_ci, names
):
    # Only the first animal was decoded, and only the labels were saved, so
    # nobody could tell which frames they were about.
    x, y, ci = xy_ci
    coords = {
        "mouse1": {"x": x, "y": y, "ci": ci},
        "mouse2": {"x": x + 500, "y": y, "ci": ci},
    }
    pose_path = save_coords_to_h5(coords, tmp_path / "mice")
    steps = {"center_data": False, "align_data": False}
    path = _checkpoint(tmp_path, T=10, T2=10, **steps)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["hyper_parameters"]["data_cfg"]["label_dict"] = names
    torch.save(checkpoint, path)

    def detect(points, **kwargs):
        is_first = points[:, 2].mean() < 250
        return ([(5, 15)] if is_first else [(0, 6), (8, 18)],)

    def forward(self, clips):
        is_first = clips[:, 0].mean(dim=(1, 2, 3)) < 250
        return torch.stack([is_first, ~is_first], dim=1).float()

    monkeypatch.setattr(behaviour_decode, "orthogonal_variance", detect)
    monkeypatch.setattr(ST_GCN_18, "forward", forward)

    saved = decode_behaviours(pose_path, path, None, str(tmp_path), "cpu")

    assert saved == str(tmp_path / "mice_poser_coords_bouts.csv")
    expected = pd.DataFrame(
        [("mouse1", 5, 15, 0), ("mouse2", 0, 6, 1), ("mouse2", 8, 18, 1)],
        columns=["animal", "start", "end", "label"],
    )
    if names:
        expected["behaviour"] = ["forward", "turn", "turn"]
    pd.testing.assert_frame_equal(pd.read_csv(saved), expected)

"""A person opens pose files from other programs and saves what they made of them."""

from __future__ import annotations

from fractions import Fraction

import av
import numpy as np
import pandas as pd
import pytest
import tables as tb
import tifffile
import torch
import yaml
import zarr
from qtpy.QtWidgets import QFileDialog, QMessageBox, QPushButton
from torch import nn
from ultralytics import YOLO

from poser import manual_bout, read_coords, save_to_h5
from poser.core.io import read_classification_h5

# A decoder of two behaviours of a 9-node fish, trained for one epoch.
CONFIG = {
    "data": {"T": 10, "T2": 10, "center_node": 5},
    "model": {"layout": "zebrafish", "num_class": 2, "num_nodes": 9},
    "trainer": {"max_epochs": 1, "accelerator": "cpu"},
    "behaviour_schema": {"labels": {0: "swim", 1: "turn"}},
}


class LabelRow(tb.IsDescription):
    """The table of labels in a classification file."""

    number = tb.Int32Col()
    classification = tb.StringCol(16)
    n_nodes = tb.Int32Col()
    start = tb.Int32Col()
    stop = tb.Int32Col()


def _click(panel, text: str) -> None:
    """Click the panel's button with this text."""
    [button] = [b for b in panel.findChildren(QPushButton) if b.text() == text]
    button.click()


def _open_file(panel, button: str, path, monkeypatch) -> list[str]:
    """Add a file with this button of the Data panel and activate it; returns warnings."""
    shown = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(path)], ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[-1]))
    _click(panel, button)
    panel._session_list.setCurrentRow(panel._session_list.count() - 1)
    _click(panel, "Activate")
    return shown


@pytest.mark.parametrize("name", ["two_mice.h5", "two_mice.csv"])
def test_a_deeplabcut_file_with_two_animals_opens(
    viewer, open_panel, tmp_path, monkeypatch, name
):
    columns = pd.MultiIndex.from_product(
        [["net"], ["mouse1", "mouse2"], ["nose", "tail"], ["x", "y", "likelihood"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    table = pd.DataFrame(np.ones((30, len(columns))), columns=columns)
    table.loc[:, ("net", "mouse2", slice(None), "x")] = 200
    table.iloc[0] = np.nan  # no mouse is found in the first frame
    pose = tmp_path / name
    if pose.suffix == ".h5":
        table.to_hdf(pose, key="df_with_missing", mode="w")
    else:
        table.to_csv(pose)

    warnings = _open_file(open_panel("data"), "Add Pose File(s)…", pose, monkeypatch)

    assert warnings == []
    points = viewer.layers["two_mice_points"]
    assert len(points.data) == 2 * 2 * 29  # animals, body points, frames
    assert set(points.data[points.properties["ind"] == 0][:, 2]) == {1}
    assert set(points.data[points.properties["ind"] == 1][:, 2]) == {200}


@pytest.fixture
def decoder(tmp_path, run_poser, data_dir):
    """A decoder trained on made-up poses."""
    rng = np.random.default_rng(0)
    pose = rng.normal(50, 5, (3, 60, 9, 1)).astype(np.float32)  # (C, T, V, M)
    np.save(tmp_path / "training_pose.npy", pose)
    np.save(tmp_path / "training_labels.npy", np.arange(60) // 10 % 2)
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(CONFIG))

    done = run_poser("train", "training_pose.npy", "--config", "decoder_config.yml")

    assert done.returncode == 0, done.stdout + done.stderr
    [checkpoint] = data_dir.glob("runs/**/last.ckpt")
    return checkpoint


def test_a_sleap_file_is_decoded_without_opening_it_first(
    viewer, open_panel, decoder, tmp_path, monkeypatch, qtbot
):
    sleap = tmp_path / "fish.analysis.h5"
    with tb.open_file(str(sleap), "w") as f:  # one track of 9 nodes over 40 frames
        f.create_array("/", "tracks", np.random.default_rng(1).normal(50, 5, (1, 2, 9, 40)))
        f.create_array("/", "point_scores", np.ones((1, 9, 40)))
    answers = {
        "getOpenFileNames": ([str(sleap)], ""),
        "getOpenFileName": (str(decoder), ""),
        "getExistingDirectory": str(tmp_path),
    }
    for dialog, answer in answers.items():
        monkeypatch.setattr(QFileDialog, dialog, lambda *_, answer=answer: answer)
    _click(open_panel("data"), "Add Pose File(s)…")
    page = open_panel("inference")._decode_page

    _click(page, "Browse for checkpoint (.ckpt)…")
    qtbot.waitUntil(page._predict_all_button.isEnabled, timeout=60_000)
    _click(page, "▶▶  Predict behaviours (all session files)")
    qtbot.waitUntil(page._predict_all_button.isEnabled, timeout=60_000)

    assert "ERROR" not in page._status.toPlainText()
    assert len(np.load(tmp_path / "fish.analysis_predictions.npy")) == 40


def test_hand_picked_bouts_can_be_saved_corrected_and_trained_on(
    tmp_path, run_poser, data_dir
):
    columns = pd.MultiIndex.from_product(
        [["net"], [f"node{v}" for v in range(9)], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    pose = np.random.default_rng(2).normal(500, 50, (200, 27))
    pd.DataFrame(pose, columns=columns).to_csv(tmp_path / "fish.csv")
    coords = read_coords(tmp_path / "fish.csv")
    bouts = {n: manual_bout(n * 20, n * 20 + 10, coords, "individual1") for n in range(8)}
    for bout in bouts.values():
        bout["classification"] = "swim"

    save_to_h5({"individual1": bouts}, tmp_path / "fish.mp4", 9, LabelRow)
    for n in (1, 3, 5, 7):
        bouts[n]["classification"] = "turn"
    saved = save_to_h5({"individual1": bouts}, tmp_path / "fish.mp4", 9, LabelRow)

    labels = [
        bout["classification"]
        for bout in read_classification_h5(saved)["individual1"].values()
    ]
    assert labels == ["swim", "turn"] * 4
    (tmp_path / "decoder_config.yml").write_text(yaml.safe_dump(CONFIG))
    done = run_poser("train", saved, "--config", "decoder_config.yml")
    assert done.returncode == 0, done.stdout + done.stderr
    assert list(data_dir.glob("runs/**/last.ckpt"))


def test_a_cleaned_recording_keeps_the_confidence_of_the_file(tmp_path):
    columns = pd.MultiIndex.from_product(
        [["net"], ["nose"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    table = pd.DataFrame(np.full((6, 3), 0.9), columns=columns)
    table["net", "nose", "x"] = [10, 11, 12, 13, 14, 15]
    table.iloc[3] = np.nan  # a frame without a detection
    table.to_csv(tmp_path / "fish.csv")

    nose = read_coords(tmp_path / "fish.csv", clean=True)["individual1"]

    assert nose["x"].iloc[0].tolist() == [10, 11, 12, 13, 14, 15]
    assert nose["ci"].iloc[0].isna().tolist() == [False] * 3 + [True] + [False] * 2


def _write_numbered_video(path, times) -> None:
    """Write a video whose frames carry their number as 8 black or white stripes."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 128, 64, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 25)
        for number, time in enumerate(times):
            stripes = np.repeat(number >> np.arange(8) & 1, 16) * 255
            image = np.broadcast_to(stripes[None, :, None], (64, 128, 3))
            frame = av.VideoFrame.from_ndarray(image.astype(np.uint8), format="rgb24")
            frame.pts, frame.time_base = time, Fraction(1, 25)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _frame_number(image) -> int:
    """Read the number _write_numbered_video drew on a frame."""
    return int(((np.asarray(image)[32, 8::16] > 127) << np.arange(8)).sum())


def test_the_viewer_shows_the_right_frames_after_the_camera_paused(
    viewer, open_panel, tmp_path, monkeypatch
):
    video = tmp_path / "paused.mp4"
    _write_numbered_video(video, [i + 25 * (i >= 100) for i in range(200)])

    warnings = _open_file(open_panel("data"), "Add Video(s)…", video, monkeypatch)

    assert warnings == []
    frames = viewer.layers["paused_video"].data
    assert [_frame_number(frames[i]) for i in (0, 70, 99, 100, 199)] == [0, 70, 99, 100, 199]


def test_an_mkv_video_opens(viewer, open_panel, tmp_path, monkeypatch):
    video = tmp_path / "fish.mkv"
    _write_numbered_video(video, range(150))

    warnings = _open_file(open_panel("data"), "Add Video(s)…", video, monkeypatch)

    assert warnings == []
    frames = viewer.layers["fish_video"].data
    assert len(frames) == 150
    assert [_frame_number(frames[i]) for i in (0, 70, 149)] == [0, 70, 149]


def test_a_tiff_stack_opens(viewer, open_panel, tmp_path, monkeypatch):
    stack = np.random.default_rng(0).integers(0, 4096, (150, 32, 48)).astype(np.uint16)
    video = tmp_path / "fish.tif"
    tifffile.imwrite(video, stack, photometric="minisblack")

    warnings = _open_file(open_panel("data"), "Add Video(s)…", video, monkeypatch)

    assert warnings == []
    np.testing.assert_array_equal(np.asarray(viewer.layers["fish_video"].data), stack)


@pytest.fixture
def spot_model(tmp_path):
    """A real YOLO pose model that finds the brightest spot, set by hand, not trained."""
    pytest.importorskip("lap")  # ultralytics would download it to track animals
    layout = {
        "nc": 1,
        "kpt_shape": [2, 3],
        # One list used three times would become a YAML alias; ultralytics reads none.
        "backbone": [[-1, 1, "Conv", [8, 3, 2]] for _ in range(3)],
        "head": [[[2], 1, "Pose", ["nc", "kpt_shape"]]],
    }
    (tmp_path / "spot-pose.yaml").write_text(yaml.safe_dump(layout))
    yolo = YOLO(tmp_path / "spot-pose.yaml")
    yolo.model.kpt_shape = layout["kpt_shape"]
    head = yolo.model.model[-1]
    with torch.no_grad():
        # Every layer passes on the mean of what it sees, so the head sees brightness.
        for layer in yolo.model.modules():
            if hasattr(layer, "act"):
                layer.act = nn.Identity()
            if isinstance(layer, nn.Conv2d) and layer is not head.dfl.conv:
                layer.weight.fill_(1 / layer.weight[0].numel())
        box, score, points = head.cv2[0][-1], head.cv3[0][-1], head.cv4[0][-1]
        box.weight.zero_()
        box.bias.copy_(torch.eye(16)[10].repeat(4) * 50)  # 10 cells to each side
        score.weight.mul_(20)
        score.bias.fill_(-10)  # a confidence of 0.5 at half the full brightness
        points.weight.zero_()
        points.bias.copy_(torch.tensor([0, 0, 9, 2, 0, 9]))  # x, y, confidence
    yolo.save(tmp_path / "spot.pt")
    return tmp_path / "spot.pt"


def _spot_recording(n_frames: int) -> np.ndarray:
    """Dark (T, 64, 64) frames from 0 to 1 with a spot that moves right, 1 pixel a frame."""
    frames = np.zeros((n_frames, 64, 64))
    for i in range(n_frames):
        frames[i, 22:28, 12 + i : 18 + i] = 1
    return frames


def test_poses_are_found_in_zarr_recordings_that_are_not_8_bit(
    tmp_path, run_poser, spot_model
):
    frames = _spot_recording(20)
    zarr.save_array(str(tmp_path / "camera_12_bit.zarr"), (frames * 2880).astype(np.uint16))
    zarr.save_array(str(tmp_path / "from_0_to_1.zarr"), frames.astype(np.float32))

    done = run_poser(
        "batch", "camera_12_bit.zarr", "from_0_to_1.zarr",
        "--mode", "pose_estimation", "--checkpoint", spot_model, "--output", "poses",
    )

    assert "2/2 files processed" in done.stdout, done.stdout + done.stderr
    for name in ("camera_12_bit", "from_0_to_1"):
        coords = read_coords(tmp_path / "poses" / f"{name}.zarr_poser_coords.h5")
        [spot] = coords.values()
        np.testing.assert_allclose(np.asarray(spot["x"])[0], np.arange(20) + 15, atol=2)
        np.testing.assert_allclose(np.asarray(spot["y"])[0], 25, atol=2)


@pytest.mark.parametrize("n_animals", [1, 2])
def test_tracked_animals_stay_whole_when_not_seen_at_first(
    tmp_path, run_poser, spot_model, n_animals
):
    right = _spot_recording(20)
    frames = right if n_animals == 1 else np.maximum(right, right[:, ::-1])
    frames[0] = 0  # the light goes on in the second frame
    zarr.save_array(str(tmp_path / "late.zarr"), (frames * 255).astype(np.uint8))

    done = run_poser(
        "batch", "late.zarr", "--individuals", n_animals,
        "--mode", "pose_estimation", "--checkpoint", spot_model, "--output", "poses",
    )

    assert "1/1 files processed" in done.stdout, done.stdout + done.stderr
    coords = read_coords(tmp_path / "poses" / "late.zarr_poser_coords.h5")
    assert len(coords) == n_animals
    for spot in coords.values():
        x = np.asarray(spot["x"])[0]
        np.testing.assert_allclose(x, [np.nan, *range(16, 35)], atol=2)

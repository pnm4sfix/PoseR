"""A person finds bouts, labels them and saves them for training."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import tables
from qtpy.QtWidgets import QPushButton

from poser._panels import analysis_panel, annotation_panel, train_panel
from poser.core.frame_export import load_classification_frames
from poser.core.session import get_session


def _animal(*moves_at: int) -> np.ndarray:
    """Pose (3, V, T) of an animal that beats its tail for 40 frames from each start."""
    rng = np.random.default_rng(0)
    pose = 100 + rng.normal(0, 0.01, (3, 5, 400))
    pose[2] = 1.0  # confidence
    t, v = np.arange(40), np.arange(5)[:, None]
    for start in moves_at:
        pose[0, :, start : start + 40] += v * 3 * np.cos(t / 3)
        pose[1, :, start : start + 40] += v * 6 * np.sin(t / 2)
    return pose


def _write_pose_file(path: Path, **animals: np.ndarray) -> Path:
    """Write the poses in the layout of PoseR's own pose files."""
    with tables.open_file(path, "w") as file:
        for name, pose in animals.items():
            file.create_array(file.create_group("/", name), "coords", pose)
    return path


def _write_video(path: Path) -> Path:
    """Write 10 black frames, 200 pixels wide and 100 high."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (200, 100)
    )
    for _ in range(10):
        writer.write(np.zeros((100, 200, 3), np.uint8))
    writer.release()
    return path


def _open_file(viewer, data, path: Path, video: Path | str = ""):
    """Add a pose file and activate it in the Data panel; return its session entry."""
    session = get_session(viewer)
    session.add(path, video)
    data._refresh_table()
    data._session_list.setCurrentRow(len(session.entries) - 1)
    _click(data, "Activate")
    return session.active


def _click(panel, text: str) -> None:
    [button] = [b for b in panel.findChildren(QPushButton) if text in b.text()]
    button.click()


@pytest.fixture
def messages(monkeypatch) -> list[str]:
    """What the message boxes said; every question is answered with Yes."""
    said = []

    def answer(parent, title, text, *buttons):
        said.append(text)
        return annotation_panel.QMessageBox.Yes

    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(annotation_panel.QMessageBox, kind, answer)
    return said


def test_labels_of_the_second_animal_are_saved_with_its_own_pose(
    viewer, open_panel, tmp_path, monkeypatch, messages
):
    resting, moving = _animal(), _animal(200)
    path = _write_pose_file(tmp_path / "two.h5", ind1=resting, ind2=moving)
    data, analysis, annotation = map(open_panel, ("data", "analysis", "annotation"))
    entry = _open_file(viewer, data, path)
    _click(analysis, "Detect")
    analysis._individual_combo.setCurrentText("ind2")
    _click(analysis, "Detect")
    for row in range(len(entry.bouts)):
        if "ind2" in annotation._bout_list.item(row).text():
            annotation._bout_list.setCurrentRow(row)
            _click(annotation, "[1]")
    monkeypatch.setattr(
        annotation_panel.QFileDialog,
        "getSaveFileName",
        lambda *args: (str(tmp_path / "two_pose.npy"), ""),
    )

    _click(annotation, "Save Training Data")

    pose = np.load(tmp_path / "two_pose.npy")  # (C, T, V, M)
    assert np.allclose(pose[..., 0].transpose(0, 2, 1), moving)
    assert 1 in np.load(tmp_path / "two_labels.npy")[200:240]
    assert "ind2" in messages[-1]


def test_raising_the_threshold_leaves_only_the_strong_movements(
    viewer, open_panel, tmp_path
):
    path = _write_pose_file(tmp_path / "fish.h5", ind1=_animal(80, 200, 320))
    data, analysis = map(open_panel, ("data", "analysis"))
    entry = _open_file(viewer, data, path)
    _click(analysis, "Detect")
    at_first = entry.bouts

    analysis._thresh_spin.setValue(50)
    _click(analysis, "Detect")

    assert len(at_first) > 3  # the jitter between the movements counts too
    assert len(entry.bouts) == 3
    for bout, start in zip(entry.bouts, (80, 200, 320), strict=True):
        assert start <= bout["start"] < bout["end"] <= start + 40


def test_egocentric_detection_ignores_what_happens_in_the_first_frame(
    viewer, open_panel, tmp_path
):
    pose = _animal(0, 150, 300)
    data, analysis = map(open_panel, ("data", "analysis"))
    analysis._method_combo.setCurrentText("egocentric")
    found = {}
    # The same recording, cut to start in the first movement or in the rest after it.
    for first in (20, 60):
        path = _write_pose_file(tmp_path / f"from{first}.h5", ind1=pose[:, :, first:])
        entry = _open_file(viewer, data, path)
        _click(analysis, "Detect")
        found[first] = [(b["start"] + first, b["end"] + first) for b in entry.bouts]

    assert [bout for bout in found[20] if bout[0] > 100] == found[60]
    assert len(found[60]) == 2


def test_a_deeplabcut_frame_is_saved_before_any_bout_is_detected(
    viewer, open_panel, recording, tmp_path, monkeypatch, messages
):
    data = open_panel("data")
    entry = _open_file(viewer, data, recording / "test_DLC_file.h5")
    analysis = open_panel("analysis")  # after the file, and its box still lists it
    combo = analysis._individual_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["individual1"]
    viewer.dims.set_point(0, 100)
    analysis._export_type_combo.setCurrentText("Classification (behaviour)")
    monkeypatch.setattr(
        analysis_panel.QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(tmp_path / "frames.h5"), ""),
    )
    monkeypatch.setattr(analysis, "_ask_label", lambda: (1, True))

    _click(analysis, "Save Current Frame")

    assert "Saved classification frame" in messages[-1]
    [pose], _ = load_classification_frames(tmp_path / "frames.h5")  # (C, V)
    x = entry.coords_data["individual1"]["x"].to_numpy()  # (V, T)
    assert np.allclose(pose[0], x[:, 100])


def test_a_frame_with_a_hidden_body_point_is_saved_for_yolo(
    viewer, open_panel, tmp_path, monkeypatch, messages
):
    x = np.array([20.0, 40.0, 60.0, 80.0, 100.0])  # one per body point
    pose = np.stack([x, x / 2, np.ones(5)])[..., None].repeat(10, axis=2)  # (3, V, T)
    pose[:, 2, 3] = np.nan  # the third point was not found in frame 3
    path = _write_pose_file(tmp_path / "fish.h5", ind1=pose)
    data, analysis = map(open_panel, ("data", "analysis"))
    _open_file(viewer, data, path, _write_video(tmp_path / "fish.avi"))
    monkeypatch.setattr(
        analysis_panel.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    viewer.dims.set_point(0, 3)

    _click(analysis, "Save Current Frame")

    label = tmp_path / "labels" / "fish_000003.txt"
    saved = np.array(label.read_text().split(), float)[5:].reshape(-1, 3)
    share = [0.1, 0.2, 0, 0.4, 0.5]  # of the width and of the height
    assert np.allclose(saved, np.transpose([share, share, [2, 2, 0, 2, 2]]))

    points = viewer.layers["fish_points"]
    last = np.flatnonzero((points.data[:, 0] == 3) & (points.data[:, 2] == 100))
    moved = points.data.copy()
    moved[last, 2] = 120
    points.data = moved  # dragged to its right place by hand
    _click(analysis, "Save Current Frame")

    saved = np.array(label.read_text().split(), float)[5:].reshape(-1, 3)
    assert np.allclose(saved[:, 0], [0.1, 0.2, 0, 0.4, 0.6])


def test_body_points_clicked_on_a_video_without_poses_are_saved_for_yolo(
    viewer, open_panel, tmp_path, monkeypatch, messages
):
    data, analysis = map(open_panel, ("data", "analysis"))
    _open_file(viewer, data, "", _write_video(tmp_path / "fish.avi"))
    monkeypatch.setattr(
        analysis_panel.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    points = viewer.add_points(ndim=3)
    for frame, y, x in ((3, 20, 40), (3, 30, 60), (5, 40, 80)):
        points.add([frame, y, x])
    viewer.dims.set_point(0, 3)

    _click(analysis, "Save Current Frame")

    label = (tmp_path / "labels" / "fish_000003.txt").read_text().split()
    assert np.allclose(np.array(label[5:], float), [0.2, 0.2, 2, 0.3, 0.3, 2])


def test_a_frame_without_an_animal_is_saved_as_such_for_yolo(
    viewer, open_panel, tmp_path, monkeypatch, messages
):
    pose = np.full((3, 5, 10), 50.0)
    pose[:, :, 3] = np.nan
    path = _write_pose_file(tmp_path / "fish.h5", ind1=pose)
    data, analysis = map(open_panel, ("data", "analysis"))
    _open_file(viewer, data, path, _write_video(tmp_path / "fish.avi"))
    monkeypatch.setattr(
        analysis_panel.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    viewer.dims.set_point(0, 3)

    _click(analysis, "Save Current Frame")

    assert (tmp_path / "images" / "fish_000003.png").is_file()
    assert (tmp_path / "labels" / "fish_000003.txt").read_text() == ""
    assert "without an animal" in messages[-1]


def test_the_animal_chosen_by_name_is_saved_for_yolo(
    viewer, open_panel, tmp_path, monkeypatch, messages
):
    mother, pup = np.full((3, 5, 10), 20.0), np.full((3, 5, 10), 80.0)
    path = _write_pose_file(tmp_path / "mice.h5", mother=mother, pup=pup)
    data, analysis = map(open_panel, ("data", "analysis"))
    _open_file(viewer, data, path, _write_video(tmp_path / "mice.avi"))
    monkeypatch.setattr(
        analysis_panel.QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    viewer.dims.set_point(0, 3)
    analysis._individual_combo.setCurrentText("pup")

    _click(analysis, "Save Current Frame")

    label = (tmp_path / "labels" / "mice_000003.txt").read_text().split()
    assert (float(label[5]), float(label[6])) == (0.4, 0.8)  # 80 of 200 and of 100


def test_training_uses_the_epochs_classes_and_name_of_the_chosen_config(
    viewer, open_panel, qtbot, tmp_path, data_dir, monkeypatch, messages
):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "fish_pose.npy", rng.normal(50, 5, (3, 80, 5, 1)))  # (C, T, V, M)
    np.save(tmp_path / "fish_labels.npy", np.arange(80) // 10 % 4)
    config = tmp_path / "decoder_config.yml"
    config.write_text(
        "model: {num_class: 4, num_nodes: 5}\n"
        "data: {T: 10, T2: 10}\n"
        "trainer: {max_epochs: 2, accelerator: cpu}\n"
        "run_name: four_behaviours\n"
    )
    dialogs = train_panel.QFileDialog
    monkeypatch.setattr(dialogs, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(dialogs, "getOpenFileName", lambda *args: (str(config), ""))
    train = open_panel("train")

    _click(train, "Add numpy training folder")
    _click(train, "Browse config")
    _click(train, "Start Training")
    qtbot.waitUntil(train._btn_train.isEnabled, timeout=300_000)

    log = train._log_text.toPlainText()
    assert "classes=4 | epochs=2" in log
    assert "Training completed" in log
    checkpoints = data_dir / "runs" / "four_behaviours" / "checkpoints"
    assert list(checkpoints.glob("best-*.ckpt"))

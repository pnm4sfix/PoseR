"""A person works through a list of recordings in the Data panel."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from qtpy.QtWidgets import QPushButton
from ultralytics import YOLO

from poser._panels import annotation_panel, data_panel, ethogram_panel, metrics_panel
from poser._panels.helpers import pose_page
from poser.core.io import save_coords_as
from poser.core.session import SessionManager, get_session


def _write_pose(path: Path, value: float = 1) -> Path:
    """Write a DeepLabCut table of 20 frames and 2 body parts, value in every cell."""
    columns = pd.MultiIndex.from_product(
        [["scorer"], ["head", "tail"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    pd.DataFrame(np.full((20, 6), value), columns=columns).to_csv(path)
    return path


def _click(panel, text: str) -> None:
    [button] = [b for b in panel.findChildren(QPushButton) if b.text() == text]
    button.click()


def _visible_layers(viewer) -> list[str]:
    return [layer.name for layer in viewer.layers if layer.visible]


def test_next_pending_opens_one_file_after_another(
    viewer, open_panel, tmp_path, monkeypatch
):
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    data = open_panel("data")
    session = get_session(viewer)
    session.add(_write_pose(tmp_path / "fish1.csv"))
    session.add(_write_pose(tmp_path / "fish2.csv"))
    data._refresh_table()

    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish1_points"]

    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish2_points"]
    assert session.active.coords_data

    data._session_list.setCurrentRow(0)
    _click(data, "Mark Done")
    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish2_points"]
    assert len(shown) == 1
    assert "only file left" in shown[0]


def _saved_session(tmp_path: Path) -> Path:
    """Save the session of an earlier day: fish1 was open and has a labelled bout."""
    earlier = SessionManager()
    earlier.add(tmp_path / "fish1.csv").bouts = [{"start": 5, "end": 9, "label": 1}]
    earlier.add(_write_pose(tmp_path / "fish2.csv"))
    earlier.activate(0)
    earlier.save(tmp_path / "day1.json")
    return tmp_path / "day1.json"


def _choose_session(path: Path, monkeypatch) -> None:
    """Choose path when Load Session asks for a file."""
    monkeypatch.setattr(
        data_panel,
        "QFileDialog",
        SimpleNamespace(getOpenFileName=lambda *args: (str(path), "")),
    )


def test_a_loaded_session_is_ready_to_work_on(
    viewer, open_panel, tmp_path, monkeypatch
):
    _write_pose(tmp_path / "fish1.csv")
    _choose_session(_saved_session(tmp_path), monkeypatch)
    monkeypatch.setattr(
        annotation_panel,
        "QFileDialog",
        SimpleNamespace(
            DontConfirmOverwrite=0,
            getSaveFileName=lambda *args, **kwargs: (str(tmp_path / "fish1.npy"), ""),
        ),
    )
    said = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(
            information=lambda *args: said.append(args[1]),
            warning=lambda *args: said.append(args[-1]),
        ),
    )
    data = open_panel("data")
    annotation = open_panel("annotation")

    _click(data, "Load Session")
    assert _visible_layers(viewer) == ["fish1_points"]

    _click(annotation, "Save Training Data (.npy)…")
    assert "No pose data on the active entry." not in said
    assert np.load(tmp_path / "fish1_labels.npy").tolist() == (
        [0] * 5 + [1] * 4 + [0] * 11
    )


def test_a_session_with_a_missing_file_stays_usable(
    viewer, open_panel, tmp_path, monkeypatch
):
    _choose_session(_saved_session(tmp_path), monkeypatch)  # fish1.csv is not there
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[-1])),
    )
    data = open_panel("data")

    _click(data, "Load Session")
    assert shown == [f"Could not parse pose file: {tmp_path / 'fish1.csv'}"]

    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish2_points"]


def test_an_opened_file_can_be_marked_done_and_removed_at_once(
    viewer, open_panel, tmp_path, monkeypatch
):
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    data = open_panel("data")
    session = get_session(viewer)
    session.add(_write_pose(tmp_path / "fish1.csv"))
    session.add(_write_pose(tmp_path / "fish2.csv"))
    data._refresh_table()

    data._session_list.setCurrentRow(1)
    _click(data, "Activate")
    _click(data, "Mark Done")
    assert [entry.status for entry in session.entries] == ["pending", "done"]

    _click(data, "Remove")
    assert [entry.stem for entry in session.entries] == ["fish1"]
    assert shown == []

    _click(data, "Remove")  # nothing is selected any more
    assert shown == ["Click a file in the list, then press Remove."]
    assert [entry.stem for entry in session.entries] == ["fish1"]


def test_a_finished_file_stays_finished_when_opened_again(
    viewer, open_panel, tmp_path, monkeypatch
):
    saved = str(tmp_path / "day1.json")
    monkeypatch.setattr(
        data_panel,
        "QFileDialog",
        SimpleNamespace(
            getSaveFileName=lambda *args: (saved, ""),
            getOpenFileName=lambda *args: (saved, ""),
        ),
    )
    data = open_panel("data")
    session = get_session(viewer)
    for name in ("fish1", "fish2", "fish3"):
        session.add(_write_pose(tmp_path / f"{name}.csv"))
    data._refresh_table()

    def open_row(row: int) -> None:
        data._session_list.setCurrentRow(row)
        _click(data, "Activate")

    def rows() -> list[tuple[str, bool]]:
        items = [data._session_list.item(row) for row in range(3)]
        return [(item.text().split()[0], item.font().bold()) for item in items]

    open_row(0)
    _click(data, "Mark Done")
    open_row(1)
    open_row(0)
    assert rows() == [("🟢", True), ("⚪", False), ("⚪", False)]

    _click(data, "Save Session")
    _click(data, "Load Session")
    assert rows() == [("🟢", True), ("⚪", False), ("⚪", False)]

    _click(data, "Next Pending ▶")
    assert rows() == [("🟢", False), ("🟡", True), ("⚪", False)]


def test_files_with_the_same_name_in_two_folders_each_show_their_points(
    viewer, open_panel, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        data_panel,
        "QFileDialog",
        SimpleNamespace(
            getExistingDirectory=lambda *args: str(tmp_path),
            getSaveFileName=lambda *args: (str(tmp_path / "all.json"), ""),
            getOpenFileName=lambda *args: (str(tmp_path / "all.json"), ""),
        ),
    )
    for folder, value in (("day1", 1), ("day2", 2)):
        (tmp_path / folder).mkdir()
        _write_pose(tmp_path / folder / "fish1.csv", value)
    data = open_panel("data")
    _click(data, "Add Folder of Pose Files…")
    session = get_session(viewer)

    def points_in_sight() -> list[float]:
        """The x of the first point of every visible layer."""
        return [layer.data[0, 2] for layer in viewer.layers if layer.visible]

    for _ in range(3):
        _click(data, "Next Pending ▶")
        day = 1 if "day1" in session.active.pose_path else 2
        assert points_in_sight() == [day]
    assert len(viewer.layers) == 2

    _click(data, "Save Session")
    _click(data, "Load Session")
    assert points_in_sight() == [day]
    assert len(viewer.layers) == 2


def _write_video(path: Path) -> Path:
    """Write a grey video of 10 frames."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
    for _ in range(10):
        writer.write(np.full((60, 80, 3), 90, np.uint8))
    writer.release()
    return path


def _write_pose_model(path: Path) -> Path:
    """Write an untrained YOLO pose model that finds an animal in every frame."""
    model = YOLO("yolo11n-pose.yaml")
    head = model.model.model[-1]
    model.model.kpt_shape = head.kpt_shape
    with torch.no_grad():
        for branch in head.cv3:
            branch[-1].bias.fill_(5)
    model.save(str(path))
    return path


def _estimate_pose(inference, model: Path, output: Path, monkeypatch, qtbot) -> None:
    """Choose a pose model, run it on the active video and wait for the end."""
    monkeypatch.setattr(
        pose_page,
        "QFileDialog",
        SimpleNamespace(
            getOpenFileName=lambda *args: (str(model), ""),
            getSaveFileName=lambda *args: (str(output), ""),
        ),
    )
    _click(inference, "Browse for custom .pt…")
    run = "▶  Run pose estimation (active video)"
    _click(inference, run)
    [button] = [b for b in inference.findChildren(QPushButton) if b.text() == run]
    qtbot.waitUntil(button.isEnabled, timeout=60_000)


def test_the_estimated_pose_stays_in_sight_when_its_video_is_opened_again(
    viewer, open_panel, tmp_path, monkeypatch, qtbot
):
    data = open_panel("data")
    inference = open_panel("inference")
    session = get_session(viewer)
    session.add("", _write_video(tmp_path / "fish1.avi"))
    session.add("", _write_video(tmp_path / "fish2.avi"))
    data._refresh_table()
    _click(data, "Next Pending ▶")
    model = _write_pose_model(tmp_path / "model.pt")

    _estimate_pose(inference, model, tmp_path / "fish1_pose.h5", monkeypatch, qtbot)
    assert _visible_layers(viewer) == ["fish1_video", "fish1_pose_points"]

    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish2_video"]

    _click(data, "Next Pending ▶")
    assert _visible_layers(viewer) == ["fish1_video", "fish1_pose_points"]


def _frame_status(ethogram) -> str:
    """What the Ethogram says about the frame in sight, without its colours."""
    text = re.sub(r"<[^>]+>|&nbsp;", " ", ethogram._frame_status.text())
    return " ".join(text.split())


def test_a_bout_set_by_hand_gets_its_frames_when_the_animal_appears_late(
    viewer, open_panel, tmp_path
):
    x = np.ones((3, 20))  # (V, T)
    x[:, :8] = np.nan  # the animal is first seen in frame 8
    save_coords_as({"ind1": {"x": x, "y": x, "ci": x}}, tmp_path / "fish1.h5")
    data = open_panel("data")
    analysis = open_panel("analysis")
    annotation = open_panel("annotation")
    ethogram = open_panel("ethogram")
    session = get_session(viewer)
    session.add(tmp_path / "fish1.h5")
    data._refresh_table()
    _click(data, "Next Pending ▶")

    viewer.dims.set_point(0, 12)
    _click(analysis, "Set Start")
    viewer.dims.set_point(0, 17)
    _click(analysis, "Set End  →  Add Bout")
    [bout] = session.active.bouts
    assert (bout["start"], bout["end"]) == (12, 17)

    viewer.dims.set_point(0, 19)
    annotation._bout_list.setCurrentRow(-1)
    annotation._bout_list.setCurrentRow(0)  # click the bout, which moves the viewer
    assert viewer.dims.point[0] == 12
    assert _frame_status(ethogram).startswith("Frame 12 | Ann: unlabelled")


def test_a_broken_pose_model_is_reported_and_another_one_can_be_tried(
    viewer, open_panel, tmp_path, monkeypatch, qtbot
):
    data = open_panel("data")
    inference = open_panel("inference")
    get_session(viewer).add("", _write_video(tmp_path / "fish1.avi"))
    data._refresh_table()
    _click(data, "Next Pending ▶")
    broken = tmp_path / "broken.pt"
    with zipfile.ZipFile(broken, "w") as archive:
        archive.writestr("notes.txt", "not a model")

    # napari raises a worker's error again in the main thread, to show it as well.
    with qtbot.capture_exceptions() as raised:
        _estimate_pose(inference, broken, tmp_path / "pose.h5", monkeypatch, qtbot)
    assert "Could not load the pose model broken.pt" in str(raised[0][1])

    model = _write_pose_model(tmp_path / "model.pt")
    _estimate_pose(inference, model, tmp_path / "pose.h5", monkeypatch, qtbot)
    assert _visible_layers(viewer) == ["fish1_video", "pose_points"]


def _browse(panel, module, button: int, path: Path, monkeypatch) -> None:
    """Choose path with the panel's Browse button of this number, from the top."""
    monkeypatch.setattr(
        module,
        "QFileDialog",
        SimpleNamespace(getOpenFileName=lambda *args: (str(path), "")),
    )
    buttons = [b for b in panel.findChildren(QPushButton) if b.text() == "Browse…"]
    buttons[button].click()


def test_results_are_never_shown_or_scored_for_another_recording(
    viewer, open_panel, tmp_path, monkeypatch
):
    data = open_panel("data")
    session = get_session(viewer)
    for name in ("fish1", "fish2"):
        session.add(_write_pose(tmp_path / f"{name}.csv"))
        np.save(tmp_path / f"{name}_predictions.npy", np.repeat([1, 2], 10))
    np.save(tmp_path / "fish1_labels.npy", np.repeat([0, 1, 0, 1], 5))
    names = {"labels": {0: "other", 1: "swim", 2: "turn"}}
    (tmp_path / "fish1_schema.json").write_text(json.dumps(names["labels"]))
    config = tmp_path / "decoder_config.yml"
    config.write_text(yaml.safe_dump({"behaviour_schema": names}))
    data._refresh_table()
    _click(data, "Next Pending ▶")
    ethogram = open_panel("ethogram")
    metrics = open_panel("metrics")
    predictions = tmp_path / "fish1_predictions.npy"
    _browse(ethogram, ethogram_panel, 1, predictions, monkeypatch)
    for button, path in enumerate((predictions, tmp_path / "fish1_labels.npy", config)):
        _browse(metrics, metrics_panel, button, path, monkeypatch)

    _click(data, "Activate")  # the same file again
    assert "Pred: swim" in _frame_status(ethogram)
    assert "accuracy 0.500" in metrics._summary.text()  # one of the two bouts

    _click(data, "Next Pending ▶")
    assert "Pred: —" in _frame_status(ethogram)
    assert "accuracy" not in metrics._summary.text()

    # These were scored against the hand labels of the first recording.
    predictions = tmp_path / "fish2_predictions.npy"
    _browse(metrics, metrics_panel, 0, predictions, monkeypatch)
    assert "accuracy" not in metrics._summary.text()
    _click(metrics, "Score")
    assert "Load hand labels first." in metrics._status.toPlainText()

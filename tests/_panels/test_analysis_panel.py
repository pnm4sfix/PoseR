"""Tests for poser._panels.analysis_panel."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from napari.components import ViewerModel

from poser._panels import analysis_panel
from poser._panels.analysis_panel import AnalysisPanel
from poser.core import bout_detection
from poser.core.pose_estimation import PoseEstimator
from poser.core.session import SessionManager
from poser.core.settings import settings

from .conftest import Dialogs


def _panel(session: SessionManager, export_type: str) -> SimpleNamespace:
    """A stand-in panel on frame 4, exporting individual ind1 as export_type."""
    return SimpleNamespace(
        _viewer=SimpleNamespace(dims=SimpleNamespace(point=(4.0, 0.0, 0.0))),
        _session=session,
        _export_type_combo=SimpleNamespace(currentText=lambda: export_type),
        _individual_combo=SimpleNamespace(currentText=lambda: "ind1"),
        show_entry=lambda entry: None,
    )


def test_yolo_frame_export_starts_in_data_frames(tmp_path, monkeypatch):
    # The folder dialog used to open wherever napari was started.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer="")  # Cancel
    monkeypatch.setattr(analysis_panel, "QFileDialog", dialogs)

    AnalysisPanel._on_export_frame(_panel(SessionManager(), "YOLO (pose estimation)"))

    assert dialogs.opened == [tmp_path / "data" / "frames"]


def test_classification_frame_is_added_to_the_chosen_file(tmp_path, monkeypatch):
    # Frames always went to classification_frames.h5, in a folder picked each time.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "swims.h5"))
    monkeypatch.setattr(analysis_panel, "QFileDialog", dialogs)
    monkeypatch.setattr(
        analysis_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: None, warning=lambda *args: None),
    )
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    zeros = np.zeros((3, 10))  # (V, T)
    session.active.coords_data = {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
    panel = _panel(session, "Classification (behaviour)")
    panel._ask_label = lambda: ("swim", True)

    AnalysisPanel._on_export_frame(panel)

    expected = tmp_path / "data" / "frames" / "classification_frames.h5"
    assert dialogs.opened == [expected]
    assert (tmp_path / "swims.h5").is_file()


def test_a_classification_frame_without_pose_data_says_so(tmp_path, monkeypatch):
    # Such an entry holds an empty dict, so the export went on and crashed.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        analysis_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "swims.h5"))
    )
    shown = []
    monkeypatch.setattr(
        analysis_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[-1])),
    )
    session = SessionManager()
    session.add("", tmp_path / "video.avi")
    session.activate(0)

    AnalysisPanel._on_export_frame(_panel(session, "Classification (behaviour)"))

    assert shown == ["No pose data loaded."]


def _yolo_panel(qtbot, tmp_path, monkeypatch, coords_data: dict) -> AnalysisPanel:
    """A panel on a black 100 x 100 video whose YOLO frames go to tmp_path."""
    viewer = ViewerModel()
    session = SessionManager(viewer=viewer)
    entry = session.add(tmp_path / "fish.h5")
    entry.coords_data = coords_data
    entry.layer_names = ["fish_points"]
    session.activate(0)
    viewer.add_image(np.zeros((5, 100, 100), np.uint8))
    points, properties = PoseEstimator.points_from_coords(coords_data)
    viewer.add_points(points, properties=properties, name="fish_points")
    monkeypatch.setattr(analysis_panel, "QFileDialog", Dialogs(answer=str(tmp_path)))
    monkeypatch.setattr(
        analysis_panel, "QMessageBox", SimpleNamespace(information=lambda *args: None)
    )
    panel = AnalysisPanel(viewer, session=session)
    qtbot.addWidget(panel)
    return panel


def _yolo_label(panel: AnalysisPanel, tmp_path, frame: int) -> list[str]:
    """Save the frame with the panel and return what its label file holds."""
    panel._viewer.dims.set_point(0, frame)
    panel._on_export_frame()
    return (tmp_path / "labels" / f"fish_{frame:06d}.txt").read_text().split()


@pytest.mark.parametrize("layer_visible", [True, False])
def test_a_missing_body_point_keeps_its_place_in_the_yolo_label(
    qtbot, tmp_path, monkeypatch, layer_visible
):
    # The row was one point short, so ultralytics refused it and later points moved up.
    x = np.repeat([[10.0], [20.0], [30.0], [40.0]], 5, axis=1)  # (V, T)
    animal = {"x": x, "y": x.copy(), "ci": np.ones((4, 5))}
    for key in animal:
        animal[key][1, 2] = np.nan  # how SLEAP stores a missing point
        animal[key][1, 3] = 0  # how other files store it
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    panel._viewer.layers["fish_points"].visible = layer_visible

    for frame in (2, 3):
        label = _yolo_label(panel, tmp_path, frame)

        assert label[5:] == [
            *("0.100000", "0.100000", "2"),
            *("0.000000", "0.000000", "0"),
            *("0.300000", "0.300000", "2"),
            *("0.400000", "0.400000", "2"),
        ]
        assert label[1:3] == ["0.250000", "0.250000"]  # the middle of the box


def _shown_messages(monkeypatch) -> list[str]:
    """What the message boxes of the panel say from now on."""
    shown = []
    boxes = SimpleNamespace(
        information=lambda *args: shown.append(args[-1]),
        warning=lambda *args: shown.append(args[-1]),
    )
    monkeypatch.setattr(analysis_panel, "QMessageBox", boxes)
    return shown


def test_points_clicked_on_a_video_without_poses_are_saved_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    # The first frames of a new species are labelled so, in a new napari Points layer.
    monkeypatch.setattr(analysis_panel, "QFileDialog", Dialogs(answer=str(tmp_path)))
    shown = _shown_messages(monkeypatch)
    viewer = ViewerModel()
    session = SessionManager(viewer=viewer)
    session.add("", tmp_path / "fish.avi")
    session.activate(0)
    viewer.add_image(np.zeros((5, 100, 100), np.uint8))
    points = viewer.add_points(ndim=3)
    for frame, y, x in ((2, 10, 20), (2, 30, 40), (4, 50, 60)):
        points.add([frame, y, x])
    panel = AnalysisPanel(viewer, session=session)
    qtbot.addWidget(panel)

    label = _yolo_label(panel, tmp_path, 2)

    assert label[5:] == ["0.200000", "0.100000", "2", "0.400000", "0.300000", "2"]
    assert "without an animal" not in shown[-1]


def test_corrections_in_a_renamed_points_layer_are_saved_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    animal = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    points = panel._viewer.layers["fish_points"]
    points.data = points.data + [0, 0, 20]
    points.name = "corrected"
    # Neither notes nor the points of another recording are the animal's pose.
    panel._session.add(tmp_path / "other.h5").layer_names = ["other_points"]
    for place, name in enumerate(("notes", "other_points")):
        panel._viewer.add_points(points.data + 40, name=name)
        panel._viewer.layers.move(len(panel._viewer.layers) - 1, place)

    label = _yolo_label(panel, tmp_path, 2)

    assert label[5:8] == ["0.300000", "0.100000", "2"]


def test_a_body_point_with_two_points_is_not_saved_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    # napari numbers an added point like the last one, which it then replaced.
    animal = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    for values in animal.values():
        values[1, 2] = np.nan
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    shown = _shown_messages(monkeypatch)
    panel._viewer.dims.set_point(0, 2)
    panel._viewer.layers["fish_points"].add([2, 50, 50])

    panel._on_export_frame()

    assert "Body point 3 of ind1 has two points in frame 2" in shown[-1]
    assert not (tmp_path / "labels").exists()


def test_an_animal_drawn_by_hand_in_a_missed_frame_is_saved_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    animal = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    for values in animal.values():
        values[:, 2] = np.nan
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    for place in (20, 30, 40, 50):  # all numbered like the last body point
        panel._viewer.layers["fish_points"].add([2, place, place])

    label = _yolo_label(panel, tmp_path, 2)

    assert label[5::3] == ["0.200000", "0.300000", "0.400000", "0.500000"]


@pytest.mark.parametrize("layer_visible", [True, False])
def test_a_yolo_frame_without_an_animal_says_so(
    qtbot, tmp_path, monkeypatch, layer_visible
):
    # The label was a box around the whole picture, and the message only said Saved.
    animal = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    animal["x"][:, 2] = animal["y"][:, 2] = np.nan
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    panel._viewer.layers["fish_points"].visible = layer_visible
    shown = _shown_messages(monkeypatch)

    assert _yolo_label(panel, tmp_path, 2) == []
    assert "as an example without an animal" in shown[-1]
    assert _yolo_label(panel, tmp_path, 1) != []
    assert "without an animal" not in shown[-1]


def test_a_false_animal_deleted_by_hand_is_not_exported_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    animal = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    points = panel._viewer.layers["fish_points"]
    points.selected_data = set(np.flatnonzero(points.data[:, 0] == 2))
    points.remove_selected()

    assert _yolo_label(panel, tmp_path, 2) == []


def test_a_frame_after_the_end_of_the_pose_data_is_not_exported_for_yolo(
    qtbot, tmp_path, monkeypatch
):
    # Nobody looked for an animal there, so it is no example without one.
    animal = {key: np.full((4, 3), 10.0) for key in ("x", "y", "ci")}
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, {"ind1": animal})
    shown = _shown_messages(monkeypatch)
    panel._viewer.dims.set_point(0, 4)

    panel._on_export_frame()

    assert "No pose data found" in shown[-1]
    assert not (tmp_path / "labels").exists()


def test_a_yolo_frame_is_saved_when_another_animals_pose_data_is_shorter(
    qtbot, tmp_path, monkeypatch
):
    # Asking whether the other animal is in the frame crashed.
    long = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    for values in long.values():
        values[:, 4] = np.nan
    short = {key: np.full((4, 2), 20.0) for key in ("x", "y", "ci")}
    coords_data = {"ind1": long, "ind2": short}
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, coords_data)
    panel._viewer.layers["fish_points"].visible = False
    panel.show_entry(panel._session.active)

    assert _yolo_label(panel, tmp_path, 3)[5] == "0.100000"
    assert _yolo_label(panel, tmp_path, 4) == []


@pytest.mark.parametrize("layer_visible", [True, False])
def test_a_yolo_frame_with_only_another_animal_is_not_saved(
    qtbot, tmp_path, monkeypatch, layer_visible
):
    # With the layer visible, the other animal was saved as the chosen one.
    here = {key: np.full((4, 5), 10.0) for key in ("x", "y", "ci")}
    away = {key: np.full((4, 5), np.nan) for key in ("x", "y", "ci")}
    coords_data = {"ind1": here, "ind2": away}
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, coords_data)
    panel._viewer.layers["fish_points"].visible = layer_visible
    shown = _shown_messages(monkeypatch)
    panel.show_entry(panel._session.active)
    panel._individual_combo.setCurrentText("ind2")

    panel._on_export_frame()

    assert "ind2 was not found in frame" in shown[-1]
    assert not (tmp_path / "labels").exists()


@pytest.mark.parametrize(
    "names", [("individual1", "individual2"), ("mother", "pup"), ("ind1", "ind10", "ind2")]
)
def test_a_yolo_frame_holds_the_chosen_animal_whatever_its_name(
    qtbot, tmp_path, monkeypatch, names
):
    # The place of the animal was guessed from its name, which works for ind1 and ind2.
    coords_data = {
        name: {key: np.full((4, 5), 10.0 * place) for key in ("x", "y", "ci")}
        for place, name in enumerate(names, 1)
    }
    panel = _yolo_panel(qtbot, tmp_path, monkeypatch, coords_data)
    panel.show_entry(panel._session.active)

    for place, name in enumerate(names, 1):
        panel._individual_combo.setCurrentText(name)
        label = _yolo_label(panel, tmp_path, 2)
        assert float(label[5]) == place / 10, name


def _recording(tmp_path, frames: int) -> SessionManager:
    """A session whose active entry holds ind1: 3 nodes over the given frames."""
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    zeros = np.zeros((3, frames))  # (V, T)
    session.active.coords_data = {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
    return session


def _bout_panel(session: SessionManager) -> SimpleNamespace:
    """A stand-in panel on frame 8, with the default bout detection parameters."""
    panel = SimpleNamespace(
        _viewer=SimpleNamespace(dims=SimpleNamespace(point=(8.0, 0.0, 0.0))),
        _session=session,
        _individual_combo=SimpleNamespace(currentText=lambda: "ind1"),
        show_entry=lambda entry: None,
        _method_combo=SimpleNamespace(currentText=lambda: "orthogonal"),
        _fps_spin=SimpleNamespace(value=lambda: 25),
        _center_node_spin=SimpleNamespace(value=lambda: 0),
        _thresh_spin=SimpleNamespace(value=lambda: 5.0),
        _min_frames_spin=SimpleNamespace(value=lambda: 10),
        _max_frames_spin=SimpleNamespace(value=lambda: 300),
        _manual_start=None,
        bouts_changed=SimpleNamespace(emit=lambda entry: None),
        _bout_count_label=SimpleNamespace(setText=lambda text: None),
        _manual_range_label=SimpleNamespace(setText=lambda text: None),
        _btn_set_end=SimpleNamespace(setEnabled=lambda enabled: None),
    )
    panel._save_bouts_to_session = lambda bouts, individual: (
        AnalysisPanel._save_bouts_to_session(panel, bouts, individual)
    )
    panel._update_bout_count = lambda *args: AnalysisPanel._update_bout_count(
        panel, *args
    )
    return panel


def _messages(caplog, level: int) -> list[str]:
    """What the analysis panel logged at level."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "poser._panels.analysis_panel" and record.levelno == level
    ]


def test_detection_logs_its_parameters_and_the_labelled_bouts_it_keeps(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger="poser")
    # The second bout is under 10 frames long and the third over 300.
    found = [(2, 20), (30, 35), (40, 400)]
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: (found, None, None, None),
    )
    session = _recording(tmp_path, frames=500)
    # 2-20 was labelled in the Annotation panel before detection was run again.
    session.active.bouts = [
        {"start": 2, "end": 20, "label": 1},
        {"start": 30, "end": 35},
    ]

    AnalysisPanel._on_detect(_bout_panel(session))

    [message] = _messages(caplog, logging.INFO)
    assert f"Detected 1 bouts on {tmp_path / 'rec_DLC.h5'} " in message
    assert "method orthogonal, fps 25, centre node 0, 10-300 frames long" in message
    assert (
        f"Stored 1 bouts on session entry {tmp_path / 'rec_DLC.h5'}: kept its 1 "
        "labelled bouts, replaced its 1 unlabelled bouts, added 0 detected bouts "
        "and dropped 1 that overlap a labelled bout; left the 0 bouts of other "
        "individuals than ind1"
    ) in _messages(caplog, logging.DEBUG)


def test_detecting_again_keeps_the_labelled_bouts_and_adds_the_others(
    tmp_path, monkeypatch
):
    # Detect replaced the entry's bouts with unlabelled ones, so every label was lost.
    found = [(5, 20), (30, 45), (62, 80), (90, 110)]
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: (found, None, None, None),
    )
    session = _recording(tmp_path, frames=200)
    session.active.bouts = [
        {"start": 10, "end": 30, "label": 1, "label_source": "hand"},
        {"start": 40, "end": 55},
        {"start": 60, "end": 75, "label": 0},
        {"start": 85, "end": 95, "label": -1},
    ]
    panel = _bout_panel(session)
    shown = []
    panel._bout_count_label = SimpleNamespace(setText=shown.append)

    AnalysisPanel._on_detect(panel)

    # 5-20 and 62-80 overlap a labelled bout; 30-45 only starts where one ends;
    # -1 is unlabelled, so 85-95 is replaced and 90-110 added.
    assert session.active.bouts == [
        {"start": 10, "end": 30, "label": 1, "label_source": "hand"},
        {"start": 30, "end": 45, "individual": "ind1"},
        {"start": 60, "end": 75, "label": 0},
        {"start": 90, "end": 110, "individual": "ind1"},
    ]
    assert shown == ["Bouts detected: 4 (2 labelled kept)"]


def test_detecting_on_one_animal_leaves_the_other_animals_bouts(tmp_path, monkeypatch):
    # A bout of ind2 was dropped wherever ind1 had a labelled bout at the same time,
    # and the unlabelled bouts of ind1 were replaced by those of ind2.
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: ([(5, 20)], None, None, None),
    )
    session = _recording(tmp_path, frames=200)
    session.active.coords_data["ind2"] = session.active.coords_data["ind1"]
    session.active.bouts = [
        {"start": 0, "end": 30, "label": 1},  # from an older session file: ind1
        {"start": 40, "end": 60, "individual": "ind1"},
        {"start": 70, "end": 90, "individual": "ind2"},
    ]
    panel = _bout_panel(session)
    panel._individual_combo = SimpleNamespace(currentText=lambda: "ind2")

    AnalysisPanel._on_detect(panel)

    assert session.active.bouts == [
        {"start": 0, "end": 30, "label": 1},
        {"start": 5, "end": 20, "individual": "ind2"},
        {"start": 40, "end": 60, "individual": "ind1"},
    ]


def test_detecting_drops_unlabelled_bouts_of_an_animal_no_longer_in_the_poses(
    tmp_path, monkeypatch
):
    # Pose estimation run again can leave an animal out. Labels are work done by hand.
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: ([(5, 20)], None, None, None),
    )
    session = _recording(tmp_path, frames=200)
    session.active.bouts = [
        {"start": 40, "end": 60, "individual": "ind2"},
        {"start": 70, "end": 90, "label": 1, "individual": "ind2"},
    ]

    AnalysisPanel._on_detect(_bout_panel(session))

    assert session.active.bouts == [
        {"start": 5, "end": 20, "individual": "ind1"},
        {"start": 70, "end": 90, "label": 1, "individual": "ind2"},
    ]


def test_the_threshold_box_reaches_the_detectors(qtbot, tmp_path, monkeypatch):
    # Detect ignored the box. It starts at what each detector used until then.
    used = []
    for method in ("orthogonal", "egocentric"):
        monkeypatch.setattr(
            bout_detection,
            f"{method}_variance",
            lambda *args, method=method, **kwargs: (
                used.append((method, kwargs.get("amd_threshold"))) or ([], None, None)
            ),
        )
    viewer = SimpleNamespace(dims=SimpleNamespace())
    panel = AnalysisPanel(viewer, session=_recording(tmp_path, frames=50))
    qtbot.addWidget(panel)

    panel._on_detect()
    panel._thresh_spin.setValue(3.5)
    panel._on_detect()
    panel._method_combo.setCurrentText("egocentric")
    panel._on_detect()
    panel._method_combo.setCurrentText("orthogonal")
    panel._on_detect()

    assert used == [
        ("orthogonal", 2.0),
        ("orthogonal", 3.5),
        ("egocentric", 7.0),
        ("orthogonal", 2.0),
    ]


def test_detected_and_added_bouts_are_sent_with_their_entry(tmp_path, monkeypatch):
    # They reached the Annotation panel only through its Load Bouts button.
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: ([(2, 20)], None, None, None),
    )
    session = _recording(tmp_path, frames=50)
    panel = _bout_panel(session)
    sent = []

    def record(entry):
        sent.append((entry, sorted((b["start"], b["end"]) for b in entry.bouts)))

    panel.bouts_changed = SimpleNamespace(emit=record)

    AnalysisPanel._on_detect(panel)
    panel._manual_start = 2
    AnalysisPanel._on_set_end(panel)  # the viewer is on frame 8

    assert sent == [
        (session.active, [(2, 20)]),
        (session.active, [(2, 8), (2, 20)]),
    ]


def test_a_manual_bout_goes_into_the_active_entrys_own_bouts_in_start_order(
    tmp_path, monkeypatch
):
    # Set End wrote the panel's own list over them: here the bouts it had detected
    # on another recording, and after reopening the panel only the new bout.
    monkeypatch.setattr(
        bout_detection,
        "orthogonal_variance",
        lambda *args, **kwargs: ([(30, 45)], None, None, None),
    )
    session = _recording(tmp_path, frames=50)
    panel = _bout_panel(session)
    shown = []
    panel._bout_count_label = SimpleNamespace(setText=shown.append)
    AnalysisPanel._on_detect(panel)
    fish2 = session.add(tmp_path / "fish2_DLC.h5")
    fish2.coords_data = session.entries[0].coords_data
    bouts = [{"start": 0, "end": 4, "label": 1}, {"start": 12, "end": 20}]
    fish2.bouts = bouts
    session.activate(1)
    ranges = []
    panel._manual_range_label = SimpleNamespace(setText=ranges.append)
    panel._manual_start = 5

    AnalysisPanel._on_set_end(panel)  # the viewer is on frame 8

    assert fish2.bouts is bouts
    assert [(b["start"], b["end"], b.get("label")) for b in bouts] == [
        (0, 4, 1),
        (5, 8, None),
        (12, 20, None),
    ]
    assert [(b["start"], b["end"]) for b in session.entries[0].bouts] == [(30, 45)]
    assert shown == ["Bouts detected: 1", "Bouts detected: 3"]
    assert ranges == ["Added: 5 → 8  (total 3 bouts)"]
    listed = AnalysisPanel.bouts.fget(panel)
    assert listed is not bouts
    assert [(b["start"], b["end"]) for b in listed] == [(0, 4), (5, 8), (12, 20)]


def test_a_manual_bout_gets_the_frames_in_sight_when_the_animal_appears_late(
    tmp_path, monkeypatch, qtbot
):
    # The slider's steps count from the first frame with points, here frame 40, so
    # 100 to 150 was stored as 60 to 110.
    session = _recording(tmp_path, frames=400)
    viewer = ViewerModel()
    viewer.add_points([[40, 0, 0], [399, 0, 0]])
    panel = AnalysisPanel(viewer, session)
    qtbot.addWidget(panel)

    viewer.dims.set_point(0, 100)
    assert panel._frame_label.text() == "Current frame: 100"
    panel._on_set_start()
    viewer.dims.set_point(0, 150)
    panel._on_set_end()

    [bout] = session.active.bouts
    assert (bout["start"], bout["end"]) == (100, 150)

    exported = []
    monkeypatch.setattr(analysis_panel, "QFileDialog", Dialogs(answer=str(tmp_path)))
    monkeypatch.setattr(panel, "_get_frame_image", exported.append)
    monkeypatch.setattr(
        analysis_panel, "QMessageBox", SimpleNamespace(warning=lambda *args: None)
    )
    panel._on_export_frame()
    assert exported == [150]


def test_added_manual_bout_is_logged(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    panel = _bout_panel(_recording(tmp_path, frames=10))
    panel._manual_start = 2

    AnalysisPanel._on_set_end(panel)  # the viewer is on frame 8

    assert panel._session.active.bouts[0]["individual"] == "ind1"
    [message] = _messages(caplog, logging.INFO)
    assert "Added manual bout 2-8 for ind1 on " in message
    assert "1 bouts in total" in message


def test_the_individual_box_lists_the_animals_of_the_entry_shown(tmp_path, qtbot):
    # It said ind1 until Detect or Set End, so saving a DeepLabCut frame crashed.
    session = _recording(tmp_path, frames=10)
    animal = session.active.coords_data.pop("ind1")
    session.active.coords_data = {"mother": animal, "pup": animal}
    panel = AnalysisPanel(SimpleNamespace(dims=SimpleNamespace()), session=session)
    qtbot.addWidget(panel)
    combo = panel._individual_combo

    def listed():
        return [combo.itemText(i) for i in range(combo.count())], combo.currentText()

    assert listed() == ([], "")
    panel.show_entry(session.active)
    assert listed() == (["mother", "pup"], "mother")
    combo.setCurrentText("pup")
    panel.show_entry(session.active)
    assert listed() == (["mother", "pup"], "pup")
    session.active.coords_data = {"father": animal, "pup": animal}
    panel._on_detect()  # new pose data does not have to come with a new entry
    assert listed() == (["father", "pup"], "pup")
    panel.show_entry(None)
    assert listed() == ([], "")


def test_detection_without_pose_data_logs_why_nothing_happened(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    shown = []
    monkeypatch.setattr(
        analysis_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[-1])),
    )

    AnalysisPanel._on_detect(_bout_panel(SessionManager()))

    [message] = _messages(caplog, logging.WARNING)
    assert "Bout detection skipped: no pose data loaded" in message
    assert shown == ["Load a pose file first."]

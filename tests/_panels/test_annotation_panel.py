"""Tests for poser._panels.annotation_panel."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QPushButton, QShortcut

from poser._panels import annotation_panel
from poser._panels.annotation_panel import AnnotationPanel
from poser.core.dataset import PoseDataset
from poser.core.session import SessionManager
from poser.core.settings import settings

from .conftest import Dialogs


def _panel(tmp_path) -> SimpleNamespace:
    """A stand-in panel: one bout labelled swim on a 10-frame, 3-node recording."""
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    session.behaviour_labels = {0: "other", 1: "swim"}
    zeros = np.zeros((3, 10))  # (V, T)
    session.active.coords_data = {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
    panel = SimpleNamespace(
        _session=session,
        _entry=session.active,
        _current_bouts=[{"start": 2, "end": 5, "label": 1}],
        _bout_list=SimpleNamespace(currentRow=lambda: 0),
        labels_changed=SimpleNamespace(emit=lambda names: None),
    )
    panel._individual_of = lambda bout: AnnotationPanel._individual_of(panel, bout)
    panel._bout_text = lambda row, name: AnnotationPanel._bout_text(panel, row, name)
    panel._save_training_files = lambda *args: AnnotationPanel._save_training_files(
        panel, *args
    )
    return panel


def test_training_data_is_saved_under_the_chosen_name(tmp_path, monkeypatch):
    # The files were named after the pose file, in a folder picked each time.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "fish1_pose.npy"))
    monkeypatch.setattr(annotation_panel, "QFileDialog", dialogs)
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(
            information=lambda *args: shown.append(args[-1]),
            warning=lambda *args: shown.append(args[-1]),
            critical=lambda *args: shown.append(args[-1]),
        ),
    )

    AnnotationPanel._on_export(_panel(tmp_path))

    assert dialogs.opened == [tmp_path / "data" / "training" / "rec_DLC_pose.npy"]
    assert np.load(tmp_path / "fish1_pose.npy").shape == (3, 10, 3, 1)  # (C, T, V, M)
    labels = np.load(tmp_path / "fish1_labels.npy")
    assert labels.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    schema = json.loads((tmp_path / "fish1_schema.json").read_text())
    assert schema == {"0": "other", "1": "swim"}


def test_the_code_shown_after_saving_loads_the_labels_as_they_were_saved(
    tmp_path, monkeypatch
):
    # The code numbered the labels anew, so unlabelled frames became class 0.
    dialogs = Dialogs(answer=str(tmp_path / "fish1_pose.npy"))
    monkeypatch.setattr(annotation_panel, "QFileDialog", dialogs)
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(
            Yes=1,
            No=2,
            question=lambda *args: 1,
            information=lambda *args: shown.append(args[-1]),
        ),
    )
    panel = _panel(tmp_path)
    panel._current_bouts.append({"start": 6, "end": 8})  # still unlabelled

    AnnotationPanel._on_export(panel)
    monkeypatch.chdir(tmp_path)
    code = shown[-1].split("Load for training with:")[1]
    dataset = eval(code.strip(), {"np": np, "PoseDataset": PoseDataset})

    labels = [int(label) for _, label in dataset]
    assert labels == [0, 0, 1, 1, 1, 0, -1, -1, 0, 0]


def _two_animals(tmp_path) -> SimpleNamespace:
    """The stand-in panel on a recording where all of ind1 is at 1 and ind2 at 2."""
    panel = _panel(tmp_path)
    panel._entry.coords_data = {
        name: {key: np.full((3, 10), at) for key in ("x", "y", "ci")}  # (V, T)
        for name, at in (("ind1", 1.0), ("ind2", 2.0))
    }
    return panel


def test_training_data_holds_the_pose_of_the_labelled_animal(tmp_path, monkeypatch):
    # It always held the first animal's pose, whoever the labels were for.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish"))
    )
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    panel = _two_animals(tmp_path)
    panel._current_bouts = [{"start": 2, "end": 5, "label": 1, "individual": "ind2"}]

    AnnotationPanel._on_export(panel)

    assert np.unique(np.load(tmp_path / "fish_pose.npy")).tolist() == [2.0]
    assert "training data of ind2 " in shown[0]


def test_each_labelled_animal_gets_its_own_training_files(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish"))
    )
    asked, shown = [], []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(
            Yes=1,
            No=2,
            question=lambda *args: asked.append(args[2]) or 1,
            information=lambda *args: shown.append(args[-1]),
        ),
    )
    panel = _two_animals(tmp_path)
    panel._entry.coords_data["ind3"] = panel._entry.coords_data["ind1"]
    panel._current_bouts = [
        {"start": 2, "end": 5, "label": 1},  # from an older session file: ind1
        {"start": 4, "end": 6, "label": 0, "individual": "ind2"},
        {"start": 6, "end": 8, "individual": "ind2"},
        {"start": 7, "end": 9, "individual": "ind3"},  # nothing labelled, not saved
    ]

    AnnotationPanel._on_export(panel)

    assert sorted(path.name for path in tmp_path.glob("fish*")) == [
        "fish_ind1_labels.npy",
        "fish_ind1_pose.npy",
        "fish_ind1_schema.json",
        "fish_ind2_labels.npy",
        "fish_ind2_pose.npy",
        "fish_ind2_schema.json",
    ]
    for name, at, frames in (
        ("ind1", 1.0, [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]),
        ("ind2", 2.0, [0, 0, 0, 0, 0, 0, -1, -1, 0, 0]),
    ):
        assert np.unique(np.load(tmp_path / f"fish_{name}_pose.npy")).tolist() == [at]
        assert np.load(tmp_path / f"fish_{name}_labels.npy").tolist() == frames
    assert [text[:29] for text in asked] == ["1 bout is still unlabelled. I"]
    assert "training data of ind1, ind2 " in shown[0]


def test_files_of_several_animals_are_replaced_only_after_a_question(
    tmp_path, monkeypatch
):
    # The save dialog asks only about the name chosen in it, not about these files.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish"))
    )
    asked = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(
            Yes=1, No=2, question=lambda *args: asked.append(args[2]) or 2
        ),
    )
    (tmp_path / "fish_ind2_pose.npy").write_text("saved before")
    panel = _two_animals(tmp_path)
    panel._current_bouts = [
        {"start": 2, "end": 5, "label": 1, "individual": "ind1"},
        {"start": 2, "end": 5, "label": 1, "individual": "ind2"},
    ]

    AnnotationPanel._on_export(panel)

    assert asked == ["fish_ind2_pose.npy already exists. Replace it and its labels?"]
    assert (tmp_path / "fish_ind2_pose.npy").read_text() == "saved before"
    assert not (tmp_path / "fish_ind1_pose.npy").exists()


def test_an_animal_missing_from_the_poses_does_not_stop_the_export(
    tmp_path, monkeypatch
):
    # Pose estimation can be run again and find fewer animals. The export then stopped
    # with the bare name of the missing one, and nothing was saved.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish"))
    )
    shown = []
    boxes = SimpleNamespace(
        warning=lambda *args: shown.append(args[-1]),
        information=lambda *args: shown.append(args[-1]),
    )
    monkeypatch.setattr(annotation_panel, "QMessageBox", boxes)
    panel = _panel(tmp_path)  # its poses hold only ind1
    panel._current_bouts = [
        {"start": 0, "end": 2, "individual": "ind2"},
        {"start": 2, "end": 5, "label": 1, "individual": "ind1"},
        {"start": 6, "end": 8, "label": 1, "individual": "ind2"},
    ]

    assert "ind2" in AnnotationPanel._bout_text(panel, 2, "swim")
    AnnotationPanel._on_export(panel)

    assert "bouts of ind2 are not saved" in shown[0]
    assert "training data of ind1 " in shown[1]
    labels = np.load(tmp_path / "fish_labels.npy")
    assert labels.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]

    del panel._current_bouts[1]
    AnnotationPanel._on_export(panel)

    assert "bouts of ind2 are not saved" in shown[2]
    assert len(shown) == 3


def test_the_ethogram_gets_the_labels_of_the_selected_bouts_animal(tmp_path, qtbot):
    # Bouts of two animals at the same time overwrote each other in one row.
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    entry = _two_animals(tmp_path)._entry
    entry.bouts = [
        {"start": 2, "end": 5, "label": 1, "individual": "ind1"},
        {"start": 2, "end": 5, "label": 2, "individual": "ind2"},
        {"start": 7, "end": 9, "label": 2, "individual": "ind2"},
    ]
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)
    sent = []
    panel.annotations_changed.connect(lambda labels: sent.append(labels.tolist()))

    panel.show_entry(entry)
    panel._bout_list.setCurrentRow(1)
    panel._bout_list.setCurrentRow(2)  # the same animal, so nothing new to draw

    assert sent == [[0, 0, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 2, 2, 2, 0, 0, 2, 2, 0]]
    assert [panel._bout_list.item(row).text() for row in range(3)] == [
        "Bout 001  ind1  frames 2–5  [behaviour_1]",
        "Bout 002  ind2  frames 2–5  [behaviour_2]",
        "Bout 003  ind2  frames 7–9  [behaviour_2]",
    ]
    # Listing the bouts again must not select the other animal's bout at 2-5.
    panel._bout_list.setCurrentRow(1)
    panel.show_entry(entry)
    assert panel._bout_list.currentRow() == 1


def test_training_data_holds_zeros_where_the_animal_was_not_found(
    tmp_path, monkeypatch
):
    # They were saved as NaN, which ruined every decoder trained on the file.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish1"))
    )
    monkeypatch.setattr(
        annotation_panel, "QMessageBox", SimpleNamespace(information=lambda *a: None)
    )
    panel = _panel(tmp_path)
    found = np.ones((3, 10))
    found[:, 4] = np.nan
    panel._entry.coords_data = {"ind1": {"x": found, "y": found, "ci": found}}

    AnnotationPanel._on_export(panel)

    pose = np.load(tmp_path / "fish1_pose.npy")
    assert pose[0, :, 0, 0].tolist() == [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
    assert not np.isnan(pose).any()


def test_name_without_the_pose_suffix_still_pairs_for_training(tmp_path, monkeypatch):
    # The Train panel pairs <stem>_pose.npy with <stem>_labels.npy.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish1"))
    )
    monkeypatch.setattr(
        annotation_panel, "QMessageBox", SimpleNamespace(information=lambda *a: None)
    )

    AnnotationPanel._on_export(_panel(tmp_path))

    assert (tmp_path / "fish1_pose.npy").is_file()
    assert (tmp_path / "fish1_labels.npy").is_file()


def test_export_question_says_unlabelled_bout_frames_are_ignored(
    tmp_path, monkeypatch
):
    # It said they would default to label 0 (other), but they are saved as -1.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        annotation_panel, "QFileDialog", Dialogs(answer=str(tmp_path / "fish1"))
    )
    asked = []

    def answer_yes(parent, title, text, buttons):
        asked.append(text)
        return annotation_panel.QMessageBox.Yes

    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=2, question=answer_yes, information=lambda *a: None),
    )
    panel = _panel(tmp_path)
    panel._current_bouts.append({"start": 6, "end": 8})

    AnnotationPanel._on_export(panel)
    first_labels = np.load(tmp_path / "fish1_labels.npy")
    panel._current_bouts.append({"start": 9, "end": 10})
    AnnotationPanel._on_export(panel)

    assert asked == [
        "1 bout is still unlabelled. Its frames are saved as -1 and ignored in "
        "training. Continue?",
        "2 bouts are still unlabelled. Their frames are saved as -1 and ignored in "
        "training. Continue?",
    ]
    assert first_labels.tolist() == [0, 0, 1, 1, 1, 0, -1, -1, 0, 0]


def _labelling_panel(tmp_path, row: int, bouts: list[dict]) -> SimpleNamespace:
    """The stand-in panel listing bouts, with row selected and label 1 clicked."""
    panel = _panel(tmp_path)
    panel._current_bouts = bouts
    panel._bout_list = SimpleNamespace(
        currentRow=lambda: row,
        count=lambda: len(bouts),
        item=lambda r: SimpleNamespace(setText=lambda text: None),
        setCurrentRow=lambda r: None,
    )
    panel.sender = lambda: SimpleNamespace(property=lambda name: 1)
    panel._assign_label = lambda index: AnnotationPanel._assign_label(panel, index)
    panel._current_label_display = SimpleNamespace(setText=lambda text: None)
    panel._update_stats = lambda: None
    panel._emit_annotations = lambda: None
    return panel


def _messages(caplog, level: int) -> list[str]:
    """What the annotation panel logged at level."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "poser._panels.annotation_panel" and record.levelno == level
    ]


def test_assigned_label_is_logged_with_its_bout_and_frames(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    panel = _labelling_panel(tmp_path, row=0, bouts=[{"start": 2, "end": 5}])

    AnnotationPanel._on_assign_label(panel)

    [message] = _messages(caplog, logging.INFO)
    assert "Assigned label 1 (swim) to bout 1, frames 2-5" in message


def test_label_click_with_no_bout_selected_logs_a_warning(tmp_path, caplog):
    # Nothing is assigned, so the bouts stay unlabelled.
    caplog.set_level(logging.DEBUG, logger="poser")
    panel = _labelling_panel(tmp_path, row=-1, bouts=[{"start": 2, "end": 5}])

    AnnotationPanel._on_assign_label(panel)

    [message] = _messages(caplog, logging.WARNING)
    assert "Label not assigned: no bout selected (row -1, 1 bouts loaded)" in message
    assert panel._current_bouts == [{"start": 2, "end": 5}]


def test_label_click_with_no_bout_selected_says_to_select_one(tmp_path, monkeypatch):
    # The click did nothing visible, so it looked lost.
    monkeypatch.setattr(annotation_panel, "QMessageBox", SimpleNamespace())  # no dialog
    panel = _labelling_panel(tmp_path, row=-1, bouts=[])
    shown = []
    panel._current_label_display = SimpleNamespace(setText=shown.append)

    AnnotationPanel._on_assign_label(panel)

    assert shown == ["Select a bout first"]


def test_a_digit_key_labels_the_selected_bout_as_its_button_does(qtbot):
    # The keys were documented but did nothing: the bout list took them as a search.
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)
    bouts = [{"start": 2, "end": 5}, {"start": 6, "end": 9}, {"start": 10, "end": 12}]
    panel.load_bouts(bouts)  # selects the first bout
    panel.show()
    QApplication.setActiveWindow(panel)  # shortcuts act only in the active window
    panel._bout_list.setFocus()

    qtbot.keyClick(panel._bout_list, Qt.Key_2)
    qtbot.keyClick(panel._bout_list, Qt.Key_0)  # the next bout, selected after a label
    qtbot.keyClick(panel._bout_list, Qt.Key_7)  # there is no label 7

    assert bouts == [
        {"start": 2, "end": 5, "label": 2, "label_source": "hand"},
        {"start": 6, "end": 9, "label": 0, "label_source": "hand"},
        {"start": 10, "end": 12},
    ]
    panel._new_label_edit.setFocus()
    qtbot.keyClick(panel._new_label_edit, Qt.Key_1)  # part of a new label's name
    assert panel._new_label_edit.text() == "1"
    assert bouts[2] == {"start": 10, "end": 12}

    panel.load_bouts([])
    panel._bout_list.setFocus()
    qtbot.keyClick(panel._bout_list, Qt.Key_1)
    assert panel._current_label_display.text() == "Select a bout first"
    # Each repeat of a held key would label the next bout; QTest cannot send repeats,
    # so the shortcuts are checked to ignore them.
    assert not any(s.autoRepeat() for s in panel.findChildren(QShortcut))


def test_behaviours_are_numbered_from_1_after_label_0_other(qtbot):
    # The first button was "[0] behaviour_0", and 0 is also every frame outside a bout.
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)
    panel.load_bouts([{"start": 2, "end": 5}])
    layout = panel._label_buttons_layout
    buttons = [layout.itemAt(i).widget() for i in range(layout.count())]

    assert [button.text() for button in buttons] == [
        "[0] other",
        "[1] behaviour_1",
        "[2] behaviour_2",
    ]
    buttons[1].click()
    assert panel._current_bouts == [
        {"start": 2, "end": 5, "label": 1, "label_source": "hand"}
    ]


def test_label_0_stays_other_when_the_labels_are_set(tmp_path, caplog):
    # A behaviour given index 0 would share it with every frame outside a bout.
    caplog.set_level(logging.WARNING, logger="poser")
    panel = _panel(tmp_path)
    panel._rebuild_label_buttons = lambda: None

    AnnotationPanel.set_behaviour_labels(panel, {0: "rest", 1: "turn"})

    assert panel._session.behaviour_labels == {0: "other", 1: "turn"}
    [warning] = _messages(caplog, logging.WARNING)
    assert "Label 0 is always other; the name 'rest' given for it is not used" in (
        warning
    )

    AnnotationPanel.set_behaviour_labels(panel, {1: "swim", 2: "turn"})

    assert panel._session.behaviour_labels == {0: "other", 1: "swim", 2: "turn"}


def test_label_names_stay_in_the_session_when_the_panel_is_reopened(qtbot):
    # Each panel kept its own label map, so reopening the panel reset the names.
    session = SessionManager()
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=session, behaviour_labels={1: "swim"})
    qtbot.addWidget(panel)
    panel._new_label_edit.setText("turn")
    panel._on_add_label()

    reopened = AnnotationPanel(viewer, session=session)
    qtbot.addWidget(reopened)

    assert session.behaviour_labels == {0: "other", 1: "swim", 2: "turn"}
    layout = reopened._label_buttons_layout
    assert [layout.itemAt(i).widget().text() for i in range(layout.count())] == [
        "[0] other",
        "[1] swim",
        "[2] turn",
    ]


def _removing_panel(tmp_path, chosen: int) -> SimpleNamespace:
    """The stand-in panel with labels swim (1) and turn (2), chosen picked to remove."""
    panel = _panel(tmp_path)  # lists the shown entry's one bout, labelled swim
    panel._session.behaviour_labels[2] = "turn"
    panel._entry.bouts = panel._current_bouts
    panel._remove_label_combo = SimpleNamespace(currentData=lambda: chosen)
    panel._rebuild_label_buttons = lambda: None
    panel.load_bouts = lambda bouts: None
    return panel


def test_remove_takes_the_chosen_label_and_unlabels_its_bouts(tmp_path, monkeypatch):
    # Remove always took the highest index, and bouts kept a label that had no name.
    asked = []

    def answer_yes(parent, title, text, buttons):
        asked.append(text)
        return annotation_panel.QMessageBox.Yes

    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=2, question=answer_yes),
    )
    panel = _removing_panel(tmp_path, chosen=1)
    fish2 = panel._session.add(tmp_path / "fish2_DLC.h5")
    fish2.bouts = [
        {"start": 0, "end": 4, "label": 1, "label_source": "hand"},
        {"start": 6, "end": 9, "label": 2},
    ]
    listed = []
    panel.load_bouts = listed.append

    AnnotationPanel._on_remove_label(panel)

    assert panel._session.behaviour_labels == {0: "other", 2: "turn"}
    assert asked == [
        "2 bouts are labelled swim in this session. Remove the label and leave them "
        "unlabelled?"
    ]
    assert panel._entry.bouts == [{"start": 2, "end": 5}]
    assert fish2.bouts == [{"start": 0, "end": 4}, {"start": 6, "end": 9, "label": 2}]
    assert listed == [panel._entry.bouts]


def test_removing_a_label_that_bouts_carry_can_be_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=2, question=lambda *args: 2),
    )
    panel = _removing_panel(tmp_path, chosen=1)

    AnnotationPanel._on_remove_label(panel)

    assert panel._session.behaviour_labels == {0: "other", 1: "swim", 2: "turn"}
    assert panel._current_bouts == [{"start": 2, "end": 5, "label": 1}]


def test_removing_a_label_one_bout_carries_asks_about_that_bout(tmp_path, monkeypatch):
    # The question read "1 bouts in this session are labelled swim".
    asked = []

    def answer_no(parent, title, text, buttons):
        asked.append(text)
        return annotation_panel.QMessageBox.No

    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(Yes=1, No=2, question=answer_no),
    )
    panel = _removing_panel(tmp_path, chosen=1)  # its one bout is labelled swim

    AnnotationPanel._on_remove_label(panel)

    assert asked == [
        "1 bout is labelled swim in this session. Remove the label and leave it "
        "unlabelled?"
    ]


def test_the_last_behaviour_label_is_not_removed(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="poser")
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[-1])),
    )
    panel = _removing_panel(tmp_path, chosen=1)
    del panel._session.behaviour_labels[2]

    AnnotationPanel._on_remove_label(panel)

    assert panel._session.behaviour_labels == {0: "other", 1: "swim"}
    assert shown == ["At least one behaviour label is required."]
    [warning] = _messages(caplog, logging.WARNING)
    assert "Behaviour label 1 (swim) not removed: at least one behaviour label is " in (
        warning
    )


def test_every_change_to_the_label_names_is_sent(tmp_path):
    # The Ethogram never got the names, so hand labels showed there as cls1, cls2.
    panel = _removing_panel(tmp_path, chosen=2)  # labels swim (1) and turn (2)
    sent = []
    panel.labels_changed = SimpleNamespace(emit=sent.append)
    panel._new_label_edit = SimpleNamespace(text=lambda: "rest", clear=lambda: None)

    AnnotationPanel._on_add_label(panel)
    AnnotationPanel._on_remove_label(panel)  # turn, which no bout carries
    AnnotationPanel.set_behaviour_labels(panel, {1: "swim", 2: "dart"})
    AnnotationPanel.show_entry(panel, panel._entry)  # as Load Session sends it

    assert sent == [
        {0: "other", 1: "swim", 2: "turn", 3: "rest"},
        {0: "other", 1: "swim", 3: "rest"},
        {0: "other", 1: "swim", 2: "dart"},
        {0: "other", 1: "swim", 2: "dart"},
    ]
    assert sent[-1] is not panel._session.behaviour_labels  # receivers get a copy


def test_remove_lists_the_behaviour_labels_and_keeps_the_one_chosen(qtbot):
    # Label 0 (other) is never listed; rebuilding the list must not change the choice.
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)
    combo = panel._remove_label_combo
    combo.setCurrentIndex(1)  # [2] behaviour_2
    panel._new_label_edit.setText("swim")
    panel._on_add_label()

    assert [combo.itemText(i) for i in range(combo.count())] == [
        "[1] behaviour_1",
        "[2] behaviour_2",
        "[3] swim",
    ]
    [remove] = [b for b in panel.findChildren(QPushButton) if b.text() == "Remove"]
    remove.click()
    assert panel._session.behaviour_labels == {0: "other", 1: "behaviour_1", 3: "swim"}
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "[1] behaviour_1",
        "[3] swim",
    ]


def test_loaded_bouts_are_logged_with_their_label_counts(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger="poser")
    monkeypatch.setattr(
        annotation_panel,
        "QListWidgetItem",
        lambda text: SimpleNamespace(setData=lambda role, value: None),
    )
    panel = _panel(tmp_path)  # a 10-frame recording
    panel._bout_list = SimpleNamespace(
        currentItem=lambda: None,
        clear=lambda: None,
        addItem=lambda item: None,
        blockSignals=lambda block: None,
        setCurrentRow=lambda row: None,
        currentRow=lambda: 0,
    )
    panel._on_bout_selected = lambda row, seek: None
    panel._update_stats = lambda: None
    panel._bouts_to_labels = lambda: AnnotationPanel._bouts_to_labels(panel)
    panel._emit_annotations = lambda: AnnotationPanel._emit_annotations(panel)
    panel.annotations_changed = SimpleNamespace(emit=lambda labels: None)
    # Detectors pad bouts, so the last one can run past the end of the recording.
    bouts = [{"start": 2, "end": 5, "label": 1}, {"start": 6, "end": 14}]

    AnnotationPanel.load_bouts(panel, bouts)

    [loaded] = _messages(caplog, logging.INFO)
    assert "Loaded 2 bouts into the annotation list: 1 labelled, 1 unlabelled" in (
        loaded
    )
    [short] = _messages(caplog, logging.WARNING)
    assert "Label array has 10 frames, shorter than the last bout end 14" in short


def test_loading_selects_the_first_unlabelled_bout_and_leaves_the_viewer(qtbot):
    # A label click right after loading did nothing: no bout was selected.
    seeks = []
    viewer = SimpleNamespace(
        dims=SimpleNamespace(set_point=lambda axis, frame: seeks.append(frame))
    )
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)

    panel.load_bouts(
        [
            {"start": 2, "end": 5, "label": 1},
            {"start": 6, "end": 9},
            {"start": 10, "end": 12},
        ]
    )

    assert panel._bout_list.currentRow() == 1
    assert panel._current_label_display.text() == "Current: [-1] unlabelled"
    assert seeks == []
    panel._bout_list.setCurrentRow(2)  # as a click, an arrow key or Next does
    assert seeks == [10]


def test_reloading_keeps_the_selected_bout_while_it_is_listed(qtbot):
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=SessionManager())
    qtbot.addWidget(panel)
    bouts = [{"start": 2, "end": 5}, {"start": 10, "end": 12}]
    panel.load_bouts(bouts)
    panel._bout_list.setCurrentRow(1)

    bouts.insert(0, {"start": 0, "end": 1})  # a bout added before the selected one
    panel.load_bouts(bouts)
    assert panel._bout_list.currentRow() == 2

    # Detecting again makes new bouts; the one with the same frames stays selected.
    panel.load_bouts([{"start": 0, "end": 1}, {"start": 10, "end": 12}])
    assert panel._bout_list.currentRow() == 1

    # Once it is gone and every bout is labelled, the first bout is selected.
    panel.load_bouts(
        [{"start": 2, "end": 5, "label": 1}, {"start": 6, "end": 9, "label": 1}]
    )
    assert panel._bout_list.currentRow() == 0

    panel.load_bouts([])
    assert panel._current_label_display.text() == "Current: —"


def test_label_track_is_as_long_as_a_data_panel_recording(tmp_path):
    # The Data panel keeps coords as (V, T) DataFrames; the track was V frames long.
    panel = _panel(tmp_path)  # one bout labelled swim, frames 2-5
    table = pd.DataFrame(np.zeros((3, 10)))  # (V, T)
    panel._session.active.coords_data = {"ind1": {"x": table, "y": table, "ci": table}}

    labels = AnnotationPanel._bouts_to_labels(panel)

    assert labels.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]


def test_labels_are_written_to_the_bouts_of_the_entry_shown(tmp_path, qtbot):
    # After another file was activated, the panel kept listing and labelling the
    # previous file's bouts.
    session = SessionManager()
    fish1 = session.add(tmp_path / "fish1_DLC.h5")
    fish2 = session.add(tmp_path / "fish2_DLC.h5")
    fish1.bouts = [{"start": 2, "end": 5}, {"start": 10, "end": 12}]
    fish2.bouts = [{"start": 0, "end": 4}, {"start": 10, "end": 12}]
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=session)
    qtbot.addWidget(panel)
    panel.show_entry(fish1)
    panel._bout_list.setCurrentRow(1)

    panel.show_entry(fish2)

    # fish2's bout over the same frames is another bout, so it is not kept selected.
    assert panel._bout_list.currentRow() == 0
    layout = panel._label_buttons_layout
    layout.itemAt(1).widget().click()  # [1] behaviour_1
    assert fish2.bouts[0] == {"start": 0, "end": 4, "label": 1, "label_source": "hand"}
    assert fish1.bouts == [{"start": 2, "end": 5}, {"start": 10, "end": 12}]

    panel.show_entry(None)
    assert panel._bout_list.count() == 0


def test_load_bouts_lists_the_active_entry_even_without_bouts(
    tmp_path, qtbot, monkeypatch
):
    # The list kept the bouts of the entry activated before.
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[1])),
    )
    session = SessionManager()
    fish1 = session.add(tmp_path / "fish1_DLC.h5")
    fish1.bouts = [{"start": 2, "end": 5}]
    session.add(tmp_path / "fish2_DLC.h5")
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=session)
    qtbot.addWidget(panel)
    session.activate(0)
    panel._on_load_from_session()
    session.activate(1)  # no bouts on fish2 yet

    panel._on_load_from_session()

    assert panel._bout_list.count() == 0
    assert shown == ["No bouts"]


def test_a_loaded_session_shows_its_bouts_under_its_label_names(tmp_path):
    # Session files kept neither, so Load Session lost the bouts, labels and names.
    saved = SessionManager()
    saved.add(tmp_path / "fish1_DLC.h5")
    saved.activate(0)
    saved.behaviour_labels[3] = "swim"
    saved.active.bouts = [{"start": 2, "end": 5, "label": 3}, {"start": 6, "end": 9}]
    saved.save(tmp_path / "day1.json")
    session = SessionManager()
    listed, buttons, sent = [], [], []
    panel = SimpleNamespace(
        _session=session,
        _entry=None,
        _bout_list=SimpleNamespace(clear=lambda: None),
        _predictions=None,
        _label_from_predictions_button=SimpleNamespace(setEnabled=lambda on: None),
        load_bouts=listed.append,
        _rebuild_label_buttons=lambda: buttons.append(dict(session.behaviour_labels)),
        labels_changed=SimpleNamespace(emit=sent.append),
    )
    session.load(tmp_path / "day1.json")

    AnnotationPanel.show_entry(panel, session.active)  # as Load Session sends it

    assert listed == [[{"start": 2, "end": 5, "label": 3}, {"start": 6, "end": 9}]]
    assert buttons == [{0: "other", 1: "behaviour_1", 2: "behaviour_2", 3: "swim"}]
    assert sent == buttons  # the restored names, for the Ethogram


def test_label_track_and_training_data_come_from_the_entry_shown(
    tmp_path, monkeypatch
):
    # Both read the active entry, which need not be the one whose bouts are listed.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "fish1"))
    monkeypatch.setattr(annotation_panel, "QFileDialog", dialogs)
    monkeypatch.setattr(
        annotation_panel, "QMessageBox", SimpleNamespace(information=lambda *a: None)
    )
    panel = _panel(tmp_path)  # lists a bout of a 10-frame recording
    longer = panel._session.add(tmp_path / "long_DLC.h5")
    zeros = np.zeros((3, 30))  # (V, T)
    longer.coords_data = {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
    panel._session.activate(1)

    labels = AnnotationPanel._bouts_to_labels(panel)
    AnnotationPanel._on_export(panel)

    assert len(labels) == 10
    assert dialogs.opened == [tmp_path / "data" / "training" / "rec_DLC_pose.npy"]
    assert np.load(tmp_path / "fish1_pose.npy").shape == (3, 10, 3, 1)  # (C, T, V, M)


def _predicted_panel(tmp_path, bouts, predictions, checkpoint) -> SimpleNamespace:
    """The stand-in panel listing bouts, with predictions kept; calls records output."""
    panel = _panel(tmp_path)  # labels other (0) and swim (1)
    panel.calls = []
    panel._current_bouts = bouts
    panel._predictions = predictions
    panel._checkpoint = checkpoint
    panel._map_classes_to_labels = lambda names, votes: (
        AnnotationPanel._map_classes_to_labels(panel, names, votes)
    )
    panel._rebuild_label_buttons = lambda: panel.calls.append("buttons")
    panel.labels_changed = SimpleNamespace(emit=panel.calls.append)
    panel.load_bouts = panel.calls.append
    panel._current_label_display = SimpleNamespace(setText=panel.calls.append)
    return panel


def test_bouts_without_a_hand_label_are_labelled_from_the_predictions(tmp_path):
    # Nothing labelled bouts from a decoder, although the docs said it would.
    checkpoint = tmp_path / "decoder.ckpt"
    names = {0: "other", 1: "turn", 2: "swim"}
    torch.save({"hyper_parameters": {"data_cfg": {"label_dict": names}}}, checkpoint)
    predictions = np.repeat([1, 2, 2, 2, 0], 4)  # 20 frames
    bouts = [
        {"start": 0, "end": 4},
        {"start": 4, "end": 8, "label": 1, "label_source": "hand"},
        {"start": 8, "end": 12, "label": 0},  # no source, so perhaps by hand
        {"start": 12, "end": 16, "label": 0, "label_source": "decoder"},
        {"start": 16, "end": 20, "label": -1},
        {"start": 30, "end": 35},  # no predicted frame
    ]
    panel = _predicted_panel(tmp_path, bouts, predictions, checkpoint)

    AnnotationPanel._on_label_from_predictions(panel)

    assert panel._session.behaviour_labels == {0: "other", 1: "swim", 2: "turn"}
    assert bouts == [
        {"start": 0, "end": 4, "label": 2, "label_source": "decoder"},
        {"start": 4, "end": 8, "label": 1, "label_source": "hand"},
        {"start": 8, "end": 12, "label": 0},
        {"start": 12, "end": 16, "label": 1, "label_source": "decoder"},
        {"start": 16, "end": 20, "label": 0, "label_source": "decoder"},
        {"start": 30, "end": 35},
    ]
    assert panel.calls == [
        "buttons",
        {0: "other", 1: "swim", 2: "turn"},  # the new name, before the labels
        bouts,
        "Labelled 3 bouts from predictions; kept 2 hand labels",
    ]


def test_predictions_label_only_the_first_animals_bouts(tmp_path):
    # The Inference panel decodes the first animal, but every bout took its classes.
    bouts = [
        {"start": 0, "end": 4, "individual": "ind1"},
        {"start": 0, "end": 4, "individual": "ind2"},
    ]
    panel = _predicted_panel(tmp_path, bouts, np.ones(10, dtype=int), None)
    panel._entry.coords_data["ind2"] = panel._entry.coords_data["ind1"]

    AnnotationPanel._on_label_from_predictions(panel)

    assert [bout.get("label") for bout in bouts] == [1, None]
    panel._current_bouts = bouts[1:]
    AnnotationPanel._on_label_from_predictions(panel)
    assert panel.calls[-1] == "The predictions are for ind1, which has no bouts"
    panel._entry.coords_data = {}  # a loaded session whose file is not activated yet
    AnnotationPanel._on_label_from_predictions(panel)
    assert panel.calls[-1] == "Activate this file in the Data panel first"
    assert "label" not in bouts[1]


def test_without_class_names_decoder_class_c_gives_label_c(tmp_path):
    # Older checkpoints store no names; a decoder trained on exported labels
    # predicts the label indices themselves.
    checkpoint = tmp_path / "old.ckpt"
    numbers = {0: 0, 1: 1, 3: 3}
    torch.save({"hyper_parameters": {"data_cfg": {"label_dict": numbers}}}, checkpoint)
    bouts = [{"start": 0, "end": 4}, {"start": 4, "end": 8}, {"start": 8, "end": 12}]
    panel = _predicted_panel(tmp_path, bouts, np.repeat([1, 3, 0], 4), checkpoint)

    AnnotationPanel._on_label_from_predictions(panel)

    assert panel._session.behaviour_labels == {0: "other", 1: "swim", 3: "class_3"}
    assert [b["label"] for b in bouts] == [1, 3, 0]


def test_the_decoder_class_other_gives_label_0_when_two_labels_are_named_other(
    tmp_path,
):
    # Add accepts a name already in the map; the last label named other was used.
    checkpoint = tmp_path / "decoder.ckpt"
    names = {0: "other", 1: "swim"}
    torch.save({"hyper_parameters": {"data_cfg": {"label_dict": names}}}, checkpoint)
    bouts = [{"start": 0, "end": 4}, {"start": 4, "end": 8}]
    panel = _predicted_panel(tmp_path, bouts, np.repeat([0, 1], 4), checkpoint)
    panel._session.behaviour_labels = {0: "other", 1: "swim", 2: "other"}

    AnnotationPanel._on_label_from_predictions(panel)

    assert [b["label"] for b in bouts] == [0, 1]
    assert panel._session.behaviour_labels == {0: "other", 1: "swim", 2: "other"}


def test_bouts_stay_unlabelled_when_the_decoder_cannot_be_read(
    tmp_path, monkeypatch, caplog
):
    # Taking class c as label c instead would label every bout of class 0 other.
    caplog.set_level(logging.ERROR, logger="poser")
    shown = []
    monkeypatch.setattr(
        annotation_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[1])),
    )
    bouts = [{"start": 0, "end": 4}]
    moved = tmp_path / "moved.ckpt"
    panel = _predicted_panel(tmp_path, bouts, np.zeros(4, dtype=int), moved)

    AnnotationPanel._on_label_from_predictions(panel)

    assert bouts == [{"start": 0, "end": 4}]
    assert shown == ["Cannot read the decoder"]
    [error] = _messages(caplog, logging.ERROR)
    assert f"No bouts labelled from predictions: cannot read {moved}" in error


def test_decoder_labels_are_listed_and_counted_apart_from_hand_labels(
    tmp_path, monkeypatch
):
    texts, stats = [], []
    monkeypatch.setattr(
        annotation_panel,
        "QListWidgetItem",
        lambda text: texts.append(text) or SimpleNamespace(setData=lambda *args: None),
    )
    panel = _panel(tmp_path)  # labels other (0) and swim (1)
    panel._bout_list = SimpleNamespace(
        currentItem=lambda: None,
        clear=lambda: None,
        addItem=lambda item: None,
        blockSignals=lambda block: None,
        setCurrentRow=lambda row: None,
    )
    panel._on_bout_selected = lambda row, seek: None
    panel._emit_annotations = lambda: None
    panel._stats_label = SimpleNamespace(setText=stats.append)
    panel._update_stats = lambda: AnnotationPanel._update_stats(panel)

    AnnotationPanel.load_bouts(
        panel,
        [
            {"start": 2, "end": 5, "label": 1, "label_source": "decoder"},
            {"start": 6, "end": 9, "label": 1, "label_source": "hand"},
            {"start": 10, "end": 12},
        ],
    )

    assert texts == [
        "Bout 001  frames 2–5  [swim, decoder]",
        "Bout 002  frames 6–9  [swim]",
        "Bout 003  frames 10–12  [unlabelled]",
    ]
    assert stats == ["2/3 labelled (1 by decoder)  |  swim: 2"]


def test_predictions_can_label_bouts_until_another_entry_is_shown(tmp_path, qtbot):
    session = SessionManager()
    fish1 = session.add(tmp_path / "fish1_DLC.h5")
    fish2 = session.add(tmp_path / "fish2_DLC.h5")
    fish1.bouts = [{"start": 0, "end": 4}]
    viewer = SimpleNamespace(dims=SimpleNamespace(set_point=lambda axis, frame: None))
    panel = AnnotationPanel(viewer, session=session)
    qtbot.addWidget(panel)
    panel.show_entry(fish1)
    button = panel._label_from_predictions_button
    assert not button.isEnabled()

    panel.set_predictions(np.full(4, 2), None)  # as the Inference panel sends them
    panel.show_entry(fish1)  # Detect again and manual bouts send the same entry
    assert button.isEnabled()
    button.click()

    assert fish1.bouts == [
        {"start": 0, "end": 4, "label": 2, "label_source": "decoder"}
    ]
    assert panel._bout_list.item(0).text() == (
        "Bout 001  frames 0–4  [behaviour_2, decoder]"
    )
    panel.show_entry(fish2)  # the predictions are for fish1's frames
    assert not button.isEnabled()

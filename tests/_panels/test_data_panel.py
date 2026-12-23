"""Tests for poser._panels.data_panel."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from napari.components import ViewerModel
from qtpy.QtCore import QItemSelectionModel

from poser._panels import data_panel
from poser._panels.data_panel import DataPanel
from poser.core.session import SessionManager
from poser.core.settings import settings

from .conftest import Dialogs


def test_save_session_starts_in_data_sessions(tmp_path, monkeypatch):
    # It used to start wherever napari was started.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "day1.json"))
    monkeypatch.setattr(data_panel, "QFileDialog", dialogs)
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")

    DataPanel._on_save_session(SimpleNamespace(_session=session))

    assert dialogs.opened == [tmp_path / "data" / "sessions" / "session.json"]
    saved = json.loads((tmp_path / "day1.json").read_text())
    assert saved["entries"][0]["pose_path"] == str(tmp_path / "rec_DLC.h5")


def test_loading_an_entry_logs_the_pose_file_and_its_points_layer(tmp_path, caplog):
    # The Analysis panel detects bouts on the coords parsed here.
    caplog.set_level(logging.DEBUG, logger="poser")
    columns = pd.MultiIndex.from_product(
        [["scorer1"], ["head", "tail"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    pose = tmp_path / "rec_DLC.csv"
    pd.DataFrame(np.ones((4, 6)), columns=columns).to_csv(pose)  # 4 frames, 2 nodes
    session = SessionManager()
    entry = session.add(pose)
    added = []
    viewer = SimpleNamespace(
        layers=[], add_points=lambda points, **kwargs: added.append(kwargs["name"])
    )

    DataPanel._load_entry_layers(
        SimpleNamespace(_viewer=viewer, _session=session), entry
    )

    assert added == ["rec_DLC_points"]
    loaded, layer = [
        record.getMessage()
        for record in caplog.records
        if record.name == "poser._panels.data_panel" and record.levelno == logging.INFO
    ]
    assert f"Loaded pose file {pose}: 1 individual(s)" in loaded
    assert "Added points layer rec_DLC_points: 8 points" in layer
    assert (
        "poser.core.io",
        logging.DEBUG,
        "DLC levels ['scorer', 'bodyparts', 'coords'] have no 'individuals'; "
        "reading it as one animal",
    ) in caplog.record_tuples


def test_a_multi_animal_deeplabcut_file_gives_points_for_each_animal(tmp_path):
    columns = pd.MultiIndex.from_product(
        [["scorer1"], ["mouse1", "mouse2"], ["head"], ["x", "y", "likelihood"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    pose = tmp_path / "rec_DLC.csv"
    pd.DataFrame([[1, 2, 0.9, 3, 4, 0.8]], columns=columns).to_csv(pose)

    points, properties, coords_data = data_panel._load_pose_as_points(str(pose))

    assert list(coords_data) == ["mouse1", "mouse2"]
    assert points.tolist() == [[0, 2, 1], [0, 4, 3]]  # frame, y, x
    assert properties["ind"].tolist() == [0, 1]


def test_an_unreadable_pose_file_is_logged_with_its_traceback(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger="poser")
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: shown.append(args[-1])),
    )
    pose = tmp_path / "rec_DLC.csv"
    pose.write_text("not a pose table\n")
    session = SessionManager()
    entry = session.add(pose)

    DataPanel._load_entry_layers(
        SimpleNamespace(_viewer=SimpleNamespace(layers=[]), _session=session), entry
    )

    assert shown == [f"Could not parse pose file: {pose}"]
    [error] = [
        record
        for record in caplog.records
        if record.name == "poser._panels.data_panel" and record.levelno == logging.ERROR
    ]
    assert f"Could not load pose file {pose}" in error.getMessage()
    assert error.exc_info is not None


def test_a_folder_without_pose_files_logs_why_nothing_was_added(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger="poser")
    monkeypatch.setattr(data_panel, "QFileDialog", Dialogs(answer=str(tmp_path)))
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    session = SessionManager()

    DataPanel._on_add_folder(SimpleNamespace(_session=session))

    assert shown == ["No .h5/.hdf5/.csv files found."]
    assert session.entries == []
    [warning] = [
        record
        for record in caplog.records
        if record.name == "poser._panels.data_panel"
        and record.levelno == logging.WARNING
    ]
    assert f"under {tmp_path}; nothing added" in warning.getMessage()


def test_opening_an_entry_sends_it_to_the_other_panels(tmp_path, monkeypatch, qtbot):
    # The Annotation panel kept listing and labelling the previous file's bouts.
    # Next Pending also sent the entry on without its layers and coords.
    session = SessionManager()
    session.add(tmp_path / "fish1_DLC.h5")
    session.add(tmp_path / "fish2_DLC.h5")
    zeros = np.zeros((3, 30))  # (V, T)
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)
    monkeypatch.setattr(
        panel,
        "_load_entry_layers",
        lambda entry: setattr(
            entry, "coords_data", {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
        ),
    )
    sent = []
    panel.active_entry_changed.connect(
        lambda entry: sent.append((entry, bool(entry.coords_data)))
    )

    panel._session_list.setCurrentRow(1)
    panel._on_activate()
    panel._on_next_pending()  # fish1 is still pending

    # Sent after the layers load, as the Annotation panel takes T from the coords.
    assert sent == [(session.entries[1], True), (session.entries[0], True)]


def test_next_pending_says_when_only_the_open_file_is_left(tmp_path, monkeypatch, qtbot):
    # It opened the same file again, as if nothing had happened.
    session = SessionManager()
    session.add(tmp_path / "fish1_DLC.h5")
    session.add(tmp_path / "fish2_DLC.h5")
    session.mark_done(1)
    session.activate(0)
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)
    sent = []
    panel.active_entry_changed.connect(sent.append)

    panel._on_next_pending()

    assert shown == [
        "This is the only file left. Select it and press Mark Done when it is finished."
    ]
    assert sent == []


def test_removing_an_entry_sends_the_active_entry_or_none(tmp_path, qtbot):
    session = SessionManager()
    session.add(tmp_path / "fish1_DLC.h5")
    fish2 = session.add(tmp_path / "fish2_DLC.h5")
    session.activate(1)
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)
    sent = []
    panel.active_entry_changed.connect(sent.append)

    panel._session_list.setCurrentRow(0)
    panel._on_remove()  # fish1; the active fish2 moves up to row 0
    panel._session_list.setCurrentRow(0)
    panel._on_remove()  # fish2, so no entry is active

    assert sent == [fish2, None]


def test_the_selected_row_stays_selected(tmp_path, monkeypatch, qtbot):
    # Activate and Mark Done rebuilt the list with no row selected, so the next
    # button did nothing.
    session = SessionManager()
    for name in ("fish1", "fish2", "fish3"):
        session.add(tmp_path / f"{name}.csv")
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_load_entry_layers", lambda entry: None)
    rows = panel._session_list

    rows.setCurrentRow(1)
    panel._on_activate()
    assert rows.currentRow() == 1

    rows.setCurrentRow(2)
    panel._on_mark_done()
    assert rows.currentRow() == 2

    panel._on_next_pending()  # after fish2 and past the finished fish3
    assert rows.currentRow() == 0

    # A second click on Remove must not take the next file and its labels.
    panel._on_remove()
    assert rows.currentRow() == -1


def test_only_the_active_row_is_bold_and_a_finished_file_stays_green(tmp_path, qtbot):
    # Every row opened before stayed bold, and a finished one lost its green mark.
    session = SessionManager()
    for name in ("fish1", "fish2", "fish3"):
        session.add(tmp_path / f"{name}.csv")
    session.activate(0)
    session.mark_done(0)
    session.activate(1)
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)

    def rows() -> list[tuple[str, bool]]:
        panel._refresh_table()
        items = [panel._session_list.item(i) for i in range(3)]
        return [(item.text().split()[0], item.font().bold()) for item in items]

    assert rows() == [("🟢", False), ("🟡", True), ("⚪", False)]

    session.activate(0)  # look at the finished file again
    assert rows() == [("🟢", True), ("⚪", False), ("⚪", False)]


def test_mark_done_and_remove_ask_for_a_file_when_none_is_selected(
    tmp_path, monkeypatch, qtbot
):
    # They only wrote to the log.
    shown = []
    monkeypatch.setattr(
        data_panel,
        "QMessageBox",
        SimpleNamespace(information=lambda *args: shown.append(args[-1])),
    )
    session = SessionManager()
    session.add(tmp_path / "fish1_DLC.h5")
    panel = DataPanel(None, session)
    qtbot.addWidget(panel)

    # Qt does this when the list gets the keyboard focus: no row looks selected.
    panel._session_list.setCurrentRow(0, QItemSelectionModel.NoUpdate)
    panel._refresh_table()
    panel._session_list.setCurrentRow(0, QItemSelectionModel.NoUpdate)

    panel._on_mark_done()
    panel._on_remove()

    assert shown == [
        "Click a file in the list, then press Mark Done.",
        "Click a file in the list, then press Remove.",
    ]
    assert [entry.status for entry in session.entries] == ["pending"]


def _load_session(panel: DataPanel, path: Path, monkeypatch) -> None:
    """Choose path in the dialog of Load Session."""
    monkeypatch.setattr(
        data_panel,
        "QFileDialog",
        SimpleNamespace(getOpenFileName=lambda *args: (str(path), "")),
    )
    panel._on_load_session()


def test_loading_a_session_opens_its_active_entry(tmp_path, monkeypatch, qtbot):
    # Its row was active while its layers and pose were not loaded.
    saved = SessionManager()
    saved.add(tmp_path / "fish1_DLC.h5")
    saved.add(tmp_path / "fish2_DLC.h5")
    saved.activate(1)
    saved.save(tmp_path / "day1.json")
    session = SessionManager()
    panel = DataPanel(SimpleNamespace(layers=[]), session)
    qtbot.addWidget(panel)
    calls = []
    monkeypatch.setattr(
        panel, "_load_entry_layers", lambda entry: calls.append(("loaded", entry))
    )
    panel.active_entry_changed.connect(lambda entry: calls.append(("sent", entry)))

    _load_session(panel, tmp_path / "day1.json", monkeypatch)

    fish2 = session.entries[1]
    assert fish2.pose_path == str(tmp_path / "fish2_DLC.h5")
    assert calls == [("loaded", fish2), ("sent", fish2)]


def test_loading_a_session_hides_the_layers_of_the_one_before(
    tmp_path, monkeypatch, qtbot
):
    # Activate hides only layers of entries in the session, which are replaced here.
    saved = SessionManager()
    saved.add(tmp_path / "fish2_DLC.h5")
    saved.save(tmp_path / "nothing_active.json")
    layers = [
        SimpleNamespace(name=name, visible=True) for name in ("fish1_points", "notes")
    ]
    session = SessionManager()
    session.add(tmp_path / "fish1_DLC.h5").layer_names = ["fish1_points"]
    session.activate(0)
    panel = DataPanel(SimpleNamespace(layers=layers), session)
    qtbot.addWidget(panel)
    sent = []
    panel.active_entry_changed.connect(sent.append)
    panel._session_list.setCurrentRow(0)

    _load_session(panel, tmp_path / "nothing_active.json", monkeypatch)

    assert panel._session_list.currentRow() == -1  # row 0 is another file now
    assert [layer.visible for layer in layers] == [False, True]
    assert sent == [None]


def test_loading_a_session_again_shows_its_active_file(tmp_path, monkeypatch, qtbot):
    # Older session files name no layers, so the hidden layer of fish1 stayed hidden.
    saved = SessionManager()
    saved.add(tmp_path / "fish1.h5")
    saved.add(tmp_path / "fish2.h5")
    saved.activate(0)
    saved.save(tmp_path / "day1.json")
    pose = ([[0, 0, 0]], {}, {"ind1": {}})
    monkeypatch.setattr(data_panel, "_load_pose_as_points", lambda path: pose)
    viewer = ViewerModel()
    panel = DataPanel(viewer, SessionManager(viewer=viewer))
    qtbot.addWidget(panel)

    def visible_layers() -> list[str]:
        return [layer.name for layer in viewer.layers if layer.visible]

    _load_session(panel, tmp_path / "day1.json", monkeypatch)
    panel._on_next_pending()
    assert visible_layers() == ["fish2_points"]

    _load_session(panel, tmp_path / "day1.json", monkeypatch)
    assert visible_layers() == ["fish1_points"]

    panel._on_next_pending()
    assert visible_layers() == ["fish2_points"]

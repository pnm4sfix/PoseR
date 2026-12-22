"""A person works through a list of recordings in the Data panel."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QPushButton

from poser._panels import annotation_panel, data_panel
from poser.core.session import SessionManager, get_session


def _write_pose(path: Path) -> Path:
    """Write a DeepLabCut table of 20 frames and 2 body parts."""
    columns = pd.MultiIndex.from_product(
        [["scorer"], ["head", "tail"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    pd.DataFrame(np.ones((20, 6)), columns=columns).to_csv(path)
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

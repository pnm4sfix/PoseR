"""A person works through a list of recordings in the Data panel."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QPushButton

from poser._panels import data_panel
from poser.core.session import get_session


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

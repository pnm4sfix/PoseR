"""A person opens pose files from other programs and saves what they made of them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QFileDialog, QMessageBox, QPushButton


def _click(panel, text: str) -> None:
    """Click the panel's button with this text."""
    [button] = [b for b in panel.findChildren(QPushButton) if b.text() == text]
    button.click()


def _open_pose_file(panel, path, monkeypatch) -> list[str]:
    """Add and activate a pose file with the Data panel; returns its warnings."""
    shown = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(path)], ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[-1]))
    _click(panel, "Add Pose File(s)…")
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

    warnings = _open_pose_file(open_panel("data"), pose, monkeypatch)

    assert warnings == []
    points = viewer.layers["two_mice_points"]
    assert len(points.data) == 2 * 2 * 29  # animals, body points, frames
    assert set(points.data[points.properties["ind"] == 0][:, 2]) == {1}
    assert set(points.data[points.properties["ind"] == 1][:, 2]) == {200}

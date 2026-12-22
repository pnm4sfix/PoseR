"""A person names every animal in a group video with the Identity panel."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtWidgets import QPushButton, QShortcut

from poser._panels import data_panel, identity_panel
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.session import get_session
from poser.core.settings import settings

from ..conftest import FRAME_STEP, MOMENTS, QUICK, draw_animals


@pytest.fixture
def cage(tmp_path) -> tuple[Path, np.ndarray]:
    """A video of three animals that all hide for a while, and their masks."""
    frames = [draw_animals(frame) for frame in range(MOMENTS * FRAME_STEP)]
    path = tmp_path / "cage.avi"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=20)
        stream.height, stream.width = frames[0][0].shape
        stream.pix_fmt = "yuv420p"
        for image, _ in frames:
            colour = np.repeat(image[..., None], 3, axis=2)
            frame = av.VideoFrame.from_ndarray(colour, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    masks = np.stack([mask for _, mask in frames[::FRAME_STEP]])
    masks[18:22] = 0
    return path, masks


def _press(panel, key: str) -> None:
    """Press a key while the list of pieces has the keyboard."""
    shortcuts = {s.key().toString(): s for s in panel._pieces.findChildren(QShortcut)}
    shortcuts[key].activated.emit()


def _press_in_viewer(viewer, key: str) -> None:
    """Press a key while the viewer has the keyboard: the layer in use gets it."""
    layer = viewer.layers.selection.active
    layer.keymap[coerce_keybinding(key)](layer)


def _click_button(panel, text: str) -> None:
    [button] = [b for b in panel.findChildren(QPushButton) if b.text() == text]
    button.click()


def _activate(data, row: int) -> None:
    data._refresh_table()
    data._session_list.setCurrentRow(row)
    _click_button(data, "Activate")


def test_three_examples_name_every_animal(
    viewer, open_panel, cage, tmp_path, monkeypatch, qtbot
):
    path, masks = cage
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(
        identity_panel,
        "IdentityPipeline",
        lambda recording: IdentityPipeline(recording, QUICK),
    )
    saved = tmp_path / "names.h5"
    monkeypatch.setattr(
        identity_panel.QFileDialog, "getSaveFileName", lambda *args: (str(saved), "")
    )
    data, identity = open_panel("data"), open_panel("identity")

    def wait() -> None:
        qtbot.waitUntil(lambda: not identity._runner.is_busy, timeout=120_000)

    # Open the video and hand over the masks.
    get_session(viewer).add("", path)
    _activate(data, 0)
    viewer.layers.selection.active = viewer.add_labels(masks, name="outlines")
    _click_button(identity, "Use selected layer")
    wait()
    _click_button(identity, "Add animal")
    assert identity._pieces.count() == 6

    # Name the first three pieces: two from the list, one with a click in the viewer.
    identity._pieces.setCurrentRow(0)
    _press(identity, "1")
    _press(identity, "2")
    identity._layers.piece_clicked.emit(2)
    _press_in_viewer(viewer, "3")
    np.testing.assert_array_equal(viewer.layers["outlines"].data, masks)

    _click_button(identity, "Train and name")
    wait()
    assert identity._layers.project.names.name.tolist() == [0, 1, 2, 0, 1, 2]
    labels = viewer.layers["cage_names"].features["label"]
    assert labels[0] == "animal1"
    assert labels.iloc[-1].startswith("animal3 0.")

    # The exported file opens like every other pose file.
    _click_button(identity, "Export names and positions…")
    get_session(viewer).add(saved)
    _activate(data, 1)
    assert list(get_session(viewer).active.coords_data) == [
        "animal1",
        "animal2",
        "animal3",
    ]
    assert not viewer.layers["cage_identity"].visible
    assert identity._pieces.count() == 0


def test_a_closed_panel_comes_back_with_its_work(viewer, open_panel, cage, qtbot):
    path, masks = cage
    data, identity = open_panel("data"), open_panel("identity")
    get_session(viewer).add("", path)
    _activate(data, 0)
    viewer.layers.selection.active = viewer.add_labels(masks)
    _click_button(identity, "Use selected layer")
    qtbot.waitUntil(lambda: not identity._runner.is_busy, timeout=60_000)
    identity._pieces.setCurrentRow(0)

    viewer.window.remove_dock_widget(identity)
    _press_in_viewer(viewer, "1")
    assert identity._layers.project.examples == {}

    assert open_panel("identity") is identity
    _press_in_viewer(viewer, "1")
    assert identity._layers.project.examples == {0: 0}


def test_a_saved_session_goes_on_where_it_stopped(
    viewer, open_panel, cage, tmp_path, monkeypatch, qtbot
):
    path, masks = cage
    session_file = str(tmp_path / "session.json")
    monkeypatch.setattr(
        data_panel.QFileDialog, "getSaveFileName", lambda *args: (session_file, "")
    )
    monkeypatch.setattr(
        data_panel.QFileDialog, "getOpenFileName", lambda *args: (session_file, "")
    )
    data, identity = open_panel("data"), open_panel("identity")

    def use_masks() -> None:
        viewer.layers.selection.active = viewer.layers["outlines"]
        _click_button(identity, "Use selected layer")
        qtbot.waitUntil(lambda: not identity._runner.is_busy, timeout=60_000)

    get_session(viewer).add("", path)
    _activate(data, 0)
    viewer.add_labels(masks, name="outlines")
    use_masks()
    identity._pieces.setCurrentRow(1)
    _press(identity, "2")
    _click_button(identity, "Draw nests (optional)")
    nest = np.array([[10.0, 50.0], [10.0, 90.0], [40.0, 90.0]])
    viewer.layers["cage_nests"].add_polygons(nest)

    _click_button(data, "Save Session")
    _click_button(data, "Load Session")
    use_masks()

    project = identity._layers.project
    assert project.examples == {1: 1}
    np.testing.assert_array_equal(project.nests[0], nest[:, ::-1])
    # The layers of the session before are gone, so a click finds the right animal.
    names = [layer.name for layer in viewer.layers]
    assert sorted(names) == [
        "cage_identity",
        "cage_names",
        "cage_nests",
        "cage_video",
        "outlines",
    ]

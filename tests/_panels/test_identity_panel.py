"""Tests for poser._panels.identity_panel."""

from __future__ import annotations

import json

import numpy as np
import pytest
from napari.components import ViewerModel

from poser._panels import identity_panel
from poser._panels.identity_panel import IdentityPanel
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.schemas.identity import PieceNames
from poser.core.session import SessionManager

from .conftest import Dialogs


@pytest.fixture
def panel(cage, qtbot) -> IdentityPanel:
    """The panel with three animals that all hide for a while, so in 6 pieces."""
    masks = cage.masks.copy()
    masks[18:22] = 0
    viewer = ViewerModel(ndisplay=2)
    session = SessionManager(viewer=viewer)
    session.add("", cage.video_path)
    session.activate(0)
    panel = IdentityPanel(viewer, session)
    qtbot.addWidget(panel)
    panel.show()  # a closed panel ignores the keys
    viewer.add_labels(masks, name="my masks")
    panel._animals.set_animals(["A1", "A2", "A3"])
    panel._layer_button.click()
    _wait(panel, qtbot)
    return panel


def _wait(panel: IdentityPanel, qtbot) -> None:
    qtbot.waitUntil(lambda: not panel._runner.is_busy, timeout=20000)


def _says(panel: IdentityPanel) -> str:
    return panel._runner._status.text()


def test_the_masks_of_a_layer_become_pieces(panel):
    assert "Found 108 outlines in 6 pieces" in _says(panel)
    assert panel._pieces.count() == 6
    assert not panel._viewer.layers["my masks"].visible
    assert panel._train_button.isEnabled()


def test_a_layer_can_hold_any_numbers(panel, cage, qtbot):
    # Large ones filled the memory, and a -1 ended with a message of numpy.
    images = np.where(cage.masks > 0, cage.masks * np.int64(10**12), -1)
    panel._viewer.layers.selection.active = panel._viewer.add_labels(images)
    panel._layer_button.click()
    _wait(panel, qtbot)

    assert "Found 120 outlines in 3 pieces" in _says(panel)


def test_the_panel_fits_below_another_one_on_a_laptop(panel):
    # The whole content is more than 800 pixels high. Below the Data panel, the button
    # that starts the training was under the edge of the screen.
    assert panel.minimumSizeHint().height() < 300


def test_mask_files_are_opened_from_the_folder_of_the_video(
    panel, cage, tmp_path, monkeypatch, qtbot
):
    paths = [tmp_path / f"{number}.npz" for number in (1, 2)]
    for number, path in enumerate(paths, start=1):
        outlines = cage.masks == number
        np.savez(
            path,
            frame_ids=np.arange(len(outlines)),
            packed_masks=np.packbits(
                outlines.reshape(len(outlines), -1), axis=1, bitorder="little"
            ),
            mask_shape=np.array(outlines.shape[1:]),
            metadata_json=json.dumps({"nframes": 40, "frame_stride": 8}),
        )
    dialogs = Dialogs(answer=";".join(map(str, paths)))
    monkeypatch.setattr(identity_panel, "QFileDialog", dialogs)

    panel._files_button.click()
    _wait(panel, qtbot)

    assert dialogs.opened == [cage.video_path.parent]
    assert "Found 80 outlines in 2 pieces" in _says(panel)
    # The layers of the masks that were open before are gone.
    names = [layer.name for layer in panel._viewer.layers]
    assert names.count("cage_identity") == 1
    assert len(names) == 4


def test_a_drawn_nest_is_kept_in_the_session(panel):
    panel._nests_button.click()
    assert panel._layers._nests.mode == "add_polygon"

    panel._layers._nests.add_polygons(np.array([[10, 50], [10, 90], [40, 90]]))  # y, x

    corners = [[50, 10], [90, 10], [90, 40]]
    assert panel._session.active.meta["identity"]["nests"] == [corners]


def test_naming_goes_down_the_list(panel):
    panel._pieces.setCurrentRow(0)
    for digit in (1, 2, 3):
        panel._on_digit(digit)

    assert panel._layers.project.examples == {0: 0, 1: 1, 2: 2}
    assert panel._pieces.currentRow() == 3
    assert panel._viewer.dims.point[0] == 31 * 8  # the middle of piece 3


def test_the_list_goes_on_after_a_key_in_the_viewer(panel):
    # A turn of the mouse wheel or a move of the slider takes the keyboard from the
    # list, and then the next piece did not come.
    panel._pieces.setCurrentRow(0)

    for digit in (1, 2):
        panel._layers.digit_pressed.emit(digit)

    assert panel._layers.project.examples == {0: 0, 1: 1}
    assert panel._pieces.currentRow() == 2


def test_an_animal_that_was_clicked_keeps_the_view(panel):
    panel._viewer.dims.set_point(0, 0)
    panel._layers.piece_clicked.emit(1)
    panel._layers.digit_pressed.emit(3)

    assert panel._layers.project.examples == {1: 2}
    assert panel._pieces.currentRow() == 1

    panel._layers.digit_pressed.emit(0)
    assert panel._layers.project.examples == {}


def test_a_piece_that_is_off_the_screen_is_not_named(panel):
    panel._pieces.setCurrentRow(0)
    panel._viewer.dims.set_point(0, 300)

    panel._on_digit(1)

    assert panel._layers.project.examples == {}
    assert _says(panel) == "Choose a piece in the list or click an animal first."


def test_a_closed_panel_names_nothing(panel):
    # napari keeps the layers and their keys when the panel is closed.
    panel._pieces.setCurrentRow(0)
    panel.hide()

    panel._layers.digit_pressed.emit(1)

    assert panel._layers.project.examples == {}


def test_the_same_name_twice_in_one_frame_is_refused(panel):
    panel._pieces.setCurrentRow(0)
    panel._on_digit(1)
    panel._on_digit(1)

    assert panel._layers.project.examples == {0: 0}
    assert _says(panel) == "A1 is already another animal in frame 0."


def test_enter_keeps_the_name_that_the_software_found(panel):
    panel._layers.project.pipeline.names.name[:] = [2, 0, 1, 0, 1, 2]
    panel._layers.project.set_animals(["A1", "A2", "A3"])
    panel._pieces.setCurrentRow(0)

    panel._pieces.confirmed.emit()

    assert panel._layers.project.examples == {0: 2}
    assert panel._pieces.currentRow() == 1
    json.dumps(panel._session.active.to_dict())  # the session can still be saved


def test_masks_that_load_late_stay_hidden_behind_another_recording(panel, qtbot):
    first = panel._session.active
    panel._viewer.layers.selection.active = panel._viewer.layers["my masks"]
    panel._layer_button.click()
    panel._session.add("", "other.avi")
    panel._session.activate(1)
    panel.show_entry(panel._session.active)
    _wait(panel, qtbot)

    assert panel._layers is None
    own = [panel._viewer.layers[name] for name in first.layer_names]
    assert not any(layer.visible for layer in own)


def test_a_missing_example_is_explained(panel, qtbot):
    panel._train_button.click()
    _wait(panel, qtbot)

    assert "There is no example of A1, A2, A3 yet." in _says(panel)
    assert panel._train_button.isEnabled()


def test_after_training_the_doubtful_pieces_are_listed(panel, qtbot, monkeypatch):
    def iter_training(self, animals, given, nests):
        yield from ()
        confidence = np.array([1.0, 0.99, 0.5, 0.2, 1.0, 0.9])
        self.names = PieceNames(np.array([0, 1, 2, 0, 1, 2]), confidence)

    monkeypatch.setattr(IdentityPipeline, "iter_training", iter_training)

    panel._train_button.click()
    _wait(panel, qtbot)

    assert "3 of them may be wrong" in _says(panel)
    # The dots have moved from the middle of the animals to their heads.
    dot, middle = panel._layers._names.data[-1], panel._layers.project.pipeline
    assert dot[2] != middle.recording.center[-1, 0]
    lines = [panel._pieces.item(row).text() for row in range(3)]
    assert [line.split(" ·")[0] for line in lines] == ["A1 0.20", "A3 0.50", "A3 0.90"]


def test_after_a_training_without_doubt_the_panel_says_what_is_left(
    panel, qtbot, monkeypatch
):
    # "0 of them may be wrong. Check them" sent the person to an empty list.
    def iter_training(self, animals, given, nests):
        yield from ()
        self.names = PieceNames(np.array([0, 1, 2, 0, 1, 2]), np.ones(6))

    monkeypatch.setattr(IdentityPipeline, "iter_training", iter_training)

    panel._train_button.click()
    _wait(panel, qtbot)

    assert panel._pieces.count() == 0
    assert _says(panel).endswith("none looks doubtful. Now you can export them.")


def test_the_work_of_a_person_is_kept_in_the_session(panel, cage, qtbot):
    panel._pieces.setCurrentRow(4)
    panel._on_digit(2)
    saved = panel._session.active.to_dict()

    viewer = ViewerModel()
    session = SessionManager(viewer=viewer)
    session.add("", cage.video_path)
    session.entries[0].meta = saved["meta"]
    session.activate(0)
    later = IdentityPanel(viewer, session)
    qtbot.addWidget(later)
    assert later._animals.animals == ["A1", "A2", "A3"]
    assert "Open the masks again" in _says(later)

    viewer.add_labels(panel._viewer.layers["my masks"].data)
    later._layer_button.click()
    _wait(later, qtbot)
    assert later._layers.project.examples == {4: 1}


def test_wrong_masks_do_not_delete_the_names_given_before(panel, qtbot):
    for row, digit in ((0, 1), (1, 2)):
        panel._pieces.setCurrentRow(row)
        panel._on_digit(digit)
    saved = panel._session.active.meta["identity"]["examples"]
    right = panel._viewer.layers["my masks"]
    wrong = panel._viewer.add_labels(np.roll(right.data[::-1], 50, axis=1))

    panel._viewer.layers.selection.active = wrong
    panel._layer_button.click()
    _wait(panel, qtbot)
    assert "2 of the 2 names given before do not fit these masks" in _says(panel)
    assert panel._session.active.meta["identity"]["examples"] == saved

    panel._viewer.layers.selection.active = right
    panel._layer_button.click()
    _wait(panel, qtbot)
    assert panel._layers.project.examples == {0: 0, 1: 1}


def test_a_recording_with_fewer_pieces_can_be_opened_after_another(panel, cage, qtbot):
    # The list asked the new recording about the pieces of the old one.
    first = panel._session.active
    second = panel._session.add("", cage.video_path)
    panel._session.activate(1)
    panel.show_entry(second)
    masks = panel._viewer.add_labels(cage.masks)
    panel._viewer.layers.selection.active = masks
    panel._layer_button.click()
    _wait(panel, qtbot)
    assert panel._pieces.count() == 3

    for entry, pieces in ((first, 6), (second, 3)):
        panel._session.activate(panel._session.entries.index(entry))
        panel.show_entry(entry)
        assert panel._pieces.count() == pieces


def test_another_recording_has_its_own_animals(panel):
    first = panel._session.active
    panel._pieces.setCurrentRow(0)
    panel._on_digit(1)
    panel._session.add("", "other.avi")
    panel._session.activate(1)

    panel.show_entry(panel._session.active)
    assert panel._pieces.count() == 0
    assert not panel._train_button.isEnabled()

    panel._session.activate(0)
    panel.show_entry(first)
    assert panel._layers.project.examples == {0: 0}
    assert panel._pieces.count() == 5  # the pieces that still have no name


def test_the_panel_says_what_to_do_next(qtbot, cage):
    # It went on asking for a video after one was activated.
    session = SessionManager()
    panel = IdentityPanel(ViewerModel(), session)
    qtbot.addWidget(panel)
    assert _says(panel) == "Activate a recording with a video in the Data panel."
    assert not panel._files_button.isEnabled()

    session.add("", cage.video_path)
    session.activate(0)
    panel.show_entry(session.active)

    assert _says(panel) == "Open mask files, or select a Labels layer and use it."
    assert panel._files_button.isEnabled()


def test_names_typed_before_the_masks_are_open_are_kept(panel, cage):
    second = panel._session.add("", cage.video_path)
    panel._session.activate(1)
    panel.show_entry(second)
    assert panel._animals.animals == ["A1", "A2", "A3"]  # from the recording before
    assert panel._animals._table.item(0, 2).text() == "none yet"

    panel._animals._table.item(0, 1).setText("B1")

    assert second.meta["identity"]["animals"] == ["B1", "A2", "A3"]
    assert panel._opened[0].project.animals == ["A1", "A2", "A3"]


def test_masks_corrected_later_do_not_change_the_open_ones(panel):
    # The outlines vanished from the project, and no later name was saved.
    layer = panel._viewer.layers["my masks"]
    layer.data[9] = 0
    panel._pieces.setCurrentRow(0)

    panel._on_digit(1)

    assert len(panel._session.active.meta["identity"]["examples"]) == 1


def test_a_loaded_session_replaces_the_layers_of_the_one_before(panel, cage, qtbot):
    # Both stayed, and a click named the piece of the wrong recording.
    masks = panel._viewer.layers["my masks"]
    panel._session.entries.clear()
    again = panel._session.add("", cage.video_path)
    panel._session.activate(0)
    panel.show_entry(again)
    assert [layer.name for layer in panel._viewer.layers] == ["my masks"]
    panel._on_confirmed()  # nothing is open, so nothing happens

    panel._viewer.layers.selection.active = masks
    panel._layer_button.click()
    _wait(panel, qtbot)
    assert len(panel._opened) == 1
    assert "cage_identity" in panel._viewer.layers


def test_a_digit_without_an_animal_is_explained(panel):
    panel._pieces.setCurrentRow(0)

    panel._on_digit(7)

    assert _says(panel) == "There are 3 animals: press 1 to 3, or 0."
    assert panel._layers.project.examples == {}


def test_removed_animals_bring_their_pieces_back_into_the_list(panel, monkeypatch):
    panel._layers.project.pipeline.names.name[:] = [0, 1, 2, 0, 1, 2]
    panel._layers.project.pipeline.names.confidence[:] = 1
    panel._animals.set_animals(["A1", "A2", "A3"])
    panel._on_animals_changed()
    assert panel._pieces.count() == 0

    panel._animals._remove_button.click()

    lines = [panel._pieces.item(row).text() for row in range(panel._pieces.count())]
    assert [line.split(" ·")[0] for line in lines] == ["no name", "no name"]


def test_names_are_saved_beside_the_other_pose_files(panel, tmp_path, monkeypatch):
    dialogs = Dialogs(answer=str(tmp_path / "names.csv"))
    monkeypatch.setattr(identity_panel, "QFileDialog", dialogs)
    monkeypatch.setattr(identity_panel, "resolve_output_dir", lambda kind: tmp_path)

    panel._export_button.click()
    assert _says(panel).startswith("No animal has a name yet.")
    assert dialogs.opened == []

    panel._pieces.setCurrentRow(0)
    panel._on_digit(1)
    panel._export_button.click()
    assert dialogs.opened == [tmp_path / "cage.zarr_identity_poser_coords.h5"]
    # The table must not replace the positions, whatever name was typed.
    assert sorted(path.name for path in tmp_path.glob("names*")) == [
        "names.csv.csv",
        "names.csv.h5",
    ]
    assert "Saved names.csv.h5 and names.csv.csv" in _says(panel)

    dialogs.answer = str(tmp_path / "no folder" / "names.h5")
    panel._export_button.click()
    assert _says(panel).startswith("names.h5 could not be saved: ")


def test_only_a_mask_layer_can_be_used(panel):
    panel._viewer.layers.selection.active = panel._layers._outlines
    panel._layer_button.click()
    assert _says(panel) == "Select the Labels layer with your masks first."

    panel._viewer.layers.selection.active = None
    panel._layer_button.click()
    assert _says(panel) == "Select the Labels layer with your masks first."

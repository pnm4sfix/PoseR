"""Tests for poser._panels.helpers.identity_layers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from napari.components import ViewerModel
from napari.utils.key_bindings import coerce_keybinding

from poser._panels.helpers.identity_animals import COLOURS
from poser._panels.helpers.identity_layers import IdentityLayers
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import Masks
from poser.core.session import SessionManager

from ...conftest import FRAME_STEP


@pytest.fixture
def layers(cage, qapp) -> IdentityLayers:
    recording = Recording(
        Masks(cage.masks), cage.video_path, frames_per_moment=FRAME_STEP
    )
    project = IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])
    session = SessionManager()
    entry = session.add("", "cage.avi")
    return IdentityLayers(ViewerModel(), session, entry, project)


def _press(layers: IdentityLayers, key: str) -> None:
    """Press a key as napari does: the layer in use is asked first."""
    layer = layers._viewer.layers.selection.active
    layer.keymap[coerce_keybinding(key)](layer)


def _click(layers: IdentityLayers, frame: int, x: float, y: float, end="mouse_release"):
    layers._viewer.dims.set_point(0, frame)
    event = SimpleNamespace(type="mouse_press", position=(frame, y, x))
    steps = layers._viewer.mouse_drag_callbacks[-1](layers._viewer, event)
    next(steps)
    event.type = end
    next(steps, None)


def test_a_click_reports_the_piece_that_is_seen_there(layers):
    clicked = []
    layers.piece_clicked.connect(clicked.append)
    x, y = layers.project.pipeline.recording.center[1]

    _click(layers, 0, x, y)
    _click(layers, 3, x, y)  # between two mask images the nearer one is shown
    _click(layers, 0, 2, 2)
    _click(layers, 0, x, y, end="mouse_move")  # the picture was dragged

    assert clicked == [1, 1, None]


def test_clicks_while_drawing_a_nest_name_nothing(layers):
    clicked = []
    layers.piece_clicked.connect(clicked.append)
    layers.draw_nests(True)

    _click(layers, 0, *layers.project.pipeline.recording.center[1])

    assert clicked == []


def test_digit_keys_name_animals_instead_of_switching_on_the_eraser(layers):
    digits, confirmed = [], []
    layers.digit_pressed.connect(digits.append)
    layers.confirmed.connect(lambda: confirmed.append(True))

    layers.listen()
    for key in ("1", "0", "8", "Enter"):
        _press(layers, key)

    assert digits == [1, 0, 8]
    assert confirmed == [True]
    assert layers._outlines.mode == "pan_zoom"
    assert not layers._outlines.editable


def test_animals_get_the_colour_and_the_label_of_their_name(layers):
    layers.project.pipeline.names.name[1] = 2
    layers.project.pipeline.names.confidence[1] = 0.5
    layers.project.give(2, 0)

    layers.refresh(chosen=0)

    seen = layers._outlines.colormap.color_dict
    assert np.allclose(seen[1], [1, 1, 1, 1])  # chosen, so white
    assert np.allclose(seen[3][:3], _rgb(COLOURS[0]), atol=0.01)
    assert layers._names.features["label"][:3].tolist() == ["?", "A3 0.50", "A1"]


def test_halfway_between_two_masks_every_animal_has_one_name(layers):
    # napari showed the names of both neighbours there, so they flickered in a video.
    for frame in (4, 12):
        layers._viewer.dims.set_point(0, frame)

        places = layers._names._view_data
        assert len(places) == 6  # three names and their shadows
        # The outlines on the screen belong to the same mask image as the names.
        for y, x in places:
            assert layers._outlines.get_value((frame, y, x), world=True)


def test_a_question_mark_shows_which_animal_is_meant(layers):
    # A white outline among light grey ones was easy to miss.
    layers.project.give(2, 0)

    layers.refresh(chosen=0)
    assert layers._names.features["label"][:3].tolist() == ["?", "", "A1"]

    layers.refresh(chosen=2)
    assert layers._names.features["label"][:3].tolist() == ["", "", "A1"]


def test_a_near_view_follows_to_the_chosen_animal(layers):
    # Marks are small, so people look from near, and the next animal was out of sight.
    layers._outlines.corner_pixels = np.array([[0, 0, 0], [0, 99, 159]])  # all of it
    layers._viewer.camera.center = (0, 7, 7)
    layers.go_to(1)
    assert layers._viewer.camera.center == (0, 7, 7)

    # The middle of the second animal is in line 50, so half of it is cut off here.
    layers._outlines.corner_pixels = np.array([[0, 0, 0], [0, 51, 159]])
    layers.go_to(1)

    _, y, x = layers._viewer.camera.center
    frame = layers._viewer.dims.point[0]
    assert layers.project.pipeline.find_piece(frame, x, y) == 1


def test_no_dot_covers_the_marks_before_the_heads_are_found(layers):
    # In the middle of the body it lay on the very marks that a person looks for.
    layers.refresh(chosen=0)
    assert (layers._names.face_color[:, 3] == 0).all()

    layers.show_heads()
    layers.refresh(chosen=0)

    shadow, name = np.split(layers._names.face_color, 2)
    assert (shadow[:, 3] == 0).all()
    assert np.allclose(name[0], [1, 1, 1, 1])


def test_names_can_be_read_on_a_bright_video(layers):
    # White names vanished on bright bedding, and outlines cut off their first letter.
    layers.project.give(2, 0)
    layers.refresh(chosen=0)
    names = layers._names

    shadow, name = np.split(names.data, 2)
    away = shadow - name
    assert (away[:, 0] == 0).all()
    assert (away[:, 1:] > 0).all()
    assert (away[:, 1:] < names.size.mean() / 2).all()
    labels = names.features["label"].to_numpy()
    assert (labels[: len(name)] == labels[len(name) :]).all()
    names.text.apply(names.features)
    ink = np.broadcast_to(names.text.color._values, (len(labels), 4))
    assert np.allclose(ink[: len(name), :3], 0)
    assert np.allclose(ink[len(name) :, :3], 1)
    order = [layer.name for layer in layers._viewer.layers]
    assert order == ["cage_nests", "cage_identity", "cage_names"]


def test_a_drawn_nest_is_handed_over_at_once(layers):
    # Esc finishes a nest in napari. The nests counted only after a second press of
    # the panel's button, so whoever did not know that trained without them.
    told = []
    layers.nests_changed.connect(lambda: told.append(len(layers.project.nests)))
    layers.draw_nests(True)

    layers._nests.add_polygons(np.array([[10, 50], [10, 90], [40, 90]]))  # y, x

    assert told[-1] == 1
    assert layers.project.nests[0].tolist() == [[50, 10], [90, 10], [90, 40]]

    layers.draw_nests(False)
    assert layers._nests.mode == "pan_zoom"
    assert layers._viewer.layers.selection.active is layers._outlines


def test_a_deleted_layer_does_not_stop_the_panel(layers):
    layers._viewer.layers.remove(layers._outlines)
    layers._viewer.layers.remove(layers._nests)

    layers.listen()
    layers.draw_nests(True)
    layers.refresh(chosen=0)


def test_nobody_can_add_a_dot(layers):
    # One dot more than pictures made every later step fail.
    assert not layers._names.editable


def test_the_layers_belong_to_the_recording(layers):
    # The Data panel hides them when another recording is opened.
    names = [layer.name for layer in layers._viewer.layers]

    assert sorted(names) == ["cage_identity", "cage_names", "cage_nests"]
    assert sorted(layers.entry.layer_names) == sorted(names)


def test_removed_layers_leave_nothing_behind(layers):
    viewer = layers._viewer

    layers.remove()

    assert list(viewer.layers) == []
    assert layers._on_mouse_pressed not in viewer.mouse_drag_callbacks


def _rgb(colour: str) -> list[float]:
    return [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]

"""The outlines, names and nests of one recording, as layers in the viewer."""

from __future__ import annotations

from collections.abc import Iterator

import napari
import numpy as np
from napari.layers import Labels, Layer, Points, Shapes
from napari.utils.colormaps import DirectLabelColormap
from napari.utils.events import Event
from qtpy.QtCore import QObject, Signal

from poser._panels.helpers.identity_animals import COLOURS
from poser.core.identity.project import IdentityProject
from poser.core.session import SessionEntry, SessionManager

_NO_NAME = "#a8adb5"
_CHOSEN = "#ffffff"
# Frames by which the layers come late, so that no frame lies exactly between two mask
# images. There, napari would show the names of both.
_DELAY = 0.01


class IdentityLayers(QObject):
    """Shows who is who in the viewer, and turns clicks and keys into signals.

    The value of an outline is the number of its piece plus 1. The layer cannot be
    edited, and it gets the digit keys: in other mask layers napari uses them to
    switch on the eraser and the brush.
    """

    piece_clicked = Signal(object)  # the piece, or None for a click beside all animals
    digit_pressed = Signal(int)
    confirmed = Signal()
    nests_changed = Signal()

    def __init__(
        self,
        viewer: napari.Viewer,
        session: SessionManager,
        entry: SessionEntry,
        project: IdentityProject,
    ) -> None:
        super().__init__()
        self.entry = entry
        self.project = project
        self._viewer = viewer
        recording, piece = project.pipeline.recording, project.pipeline.piece
        step, scale = recording.frame_step, recording.pixel_scale
        offset = recording.pixel_offset
        # Counted in moments, so the layers also show between two mask images.
        self._outlines = Labels(
            recording.paint(piece + 1),
            name=session.claim_layer_name(entry, "identity"),
            scale=(step, scale, scale),
            translate=(_DELAY, offset, offset),
            opacity=1.0,
        )
        self._outlines.contour = 1
        self._outlines.editable = False
        count = len(recording)
        self._names = Points(
            self._place_names(recording.center),
            name=session.claim_layer_name(entry, "names"),
            scale=(step, 1, 1),
            translate=(_DELAY, 0, 0),
            size=recording.body_length / 8,
            face_color="transparent",
            border_width=0,
            features={"label": [""] * 2 * count},
            text={
                "string": "{label}",
                "color": ["black"] * count + ["white"] * count,
                "anchor": "upper_left",
            },
        )
        self._names.editable = False
        self._shows_heads = False
        self._nests = Shapes(
            [corners[:, ::-1] for corners in project.nests],
            ndim=2,
            shape_type="polygon",
            name=session.claim_layer_name(entry, "nests"),
            face_color="transparent",
            edge_color="white",
            edge_width=2,
        )
        # An outline above the names would cut off their first letters.
        for layer in (self._nests, self._outlines, self._names):
            viewer.add_layer(layer)
        for digit in range(len(COLOURS) + 1):
            self._outlines.bind_key(
                str(digit),
                lambda _layer, digit=digit: self.digit_pressed.emit(digit),
                overwrite=True,
            )
        self._outlines.bind_key(
            "Enter", lambda _layer: self.confirmed.emit(), overwrite=True
        )
        self._nests.events.data.connect(self._on_nests_changed)
        viewer.mouse_drag_callbacks.append(self._on_mouse_pressed)

    def listen(self) -> None:
        """Give the keyboard to the outlines, so the digit keys name animals."""
        if self._outlines in self._viewer.layers:  # the person can delete any layer
            self._viewer.layers.selection.active = self._outlines

    def refresh(self, chosen: int | None) -> None:
        """Colour every piece by its animal and write the names beside the animals.

        Args:
            chosen: The piece to show in white, with a question mark while nobody has
                named it.
        """
        project, piece = self.project, self.project.pipeline.piece
        names = project.names.name.tolist()
        colours = [COLOURS[name] if name >= 0 else _NO_NAME for name in names]
        if chosen is not None:
            colours[chosen] = _CHOSEN
        numbered = {number + 1: colour for number, colour in enumerate(colours)}
        self._outlines.colormap = DirectLabelColormap(
            color_dict={None: "transparent", 0: "transparent", **numbered}
        )
        labels = np.array([project.describe(p) for p in range(len(names))], object)
        if chosen is not None and not labels[chosen]:
            labels[chosen] = "?"
        self._names.features = {"label": np.tile(labels[piece], 2)}
        # A dot in the middle of the body would only hide the marks of the animal.
        if self._shows_heads:
            dots = np.array(colours, object)[piece].tolist()
            self._names.face_color = ["transparent"] * len(dots) + dots

    def show_heads(self) -> None:
        """Move the names from the middle of the animals to their heads, with a dot."""
        pipeline = self.project.pipeline
        places = pipeline.recording.place_body_points(pipeline.head_right)
        self._names.data = self._place_names(places[:, 0])
        self._shows_heads = True

    def go_to(self, piece: int) -> None:
        """Move the viewer to the middle of a piece, also in a near view."""
        pipeline = self.project.pipeline
        recording = pipeline.recording
        pictures = np.flatnonzero(pipeline.piece == piece)
        picture = pictures[len(pictures) // 2]
        self._viewer.dims.set_point(0, recording.moment[picture] * recording.frame_step)
        dots = np.argwhere(recording.outline(picture))
        top_left, bottom_right = self._outlines.corner_pixels[:, 1:]  # what is in sight
        if (dots < top_left).any() or (dots > bottom_right).any():
            x, y = recording.center[picture]
            self._viewer.camera.center = (0, y, x)

    def is_on_screen(self, piece: int) -> bool:
        """Tell whether a piece is seen in the frame that the viewer shows."""
        # Between two mask images the viewer shows the nearer one.
        reach = self.project.pipeline.recording.frame_step / 2
        start, end = self.project.start_frame[piece], self.project.end_frame[piece]
        return start - reach <= self._viewer.dims.point[0] <= end + reach

    def draw_nests(self, is_drawing: bool) -> None:
        """Let the person draw a polygon around each nest, or go back to naming."""
        if self._nests not in self._viewer.layers:
            return
        self._nests.mode = "add_polygon" if is_drawing else "pan_zoom"
        if is_drawing:
            self._viewer.layers.selection.active = self._nests
        else:
            self.listen()

    def hide(self) -> None:
        """Hide the layers until the recording is opened again."""
        for layer in (self._outlines, self._names, self._nests):
            layer.visible = False

    def owns(self, layer: Layer | None) -> bool:
        """Tell whether a layer is one of these."""
        return layer in (self._outlines, self._names, self._nests)

    def remove(self) -> None:
        """Take the layers out of the viewer."""
        self._viewer.mouse_drag_callbacks.remove(self._on_mouse_pressed)
        for layer in (self._outlines, self._names, self._nests):
            if layer in self._viewer.layers:
                self._viewer.layers.remove(layer)

    def _place_names(self, places: np.ndarray) -> np.ndarray:
        """Return the points of all shadows, and then those of the names above them.

        Without a dark shadow, nobody can read a white name on bright bedding.

        Args:
            places: The place of each name as x, y in the video, (P, 2).
        """
        recording = self.project.pipeline.recording
        names = np.column_stack([recording.moment, places[:, ::-1]])
        away = recording.body_length / 80
        return np.concatenate([names + [0, away, away], names])

    def _on_nests_changed(self, _event: Event) -> None:
        self.project.nests = [corners[:, ::-1] for corners in self._nests.data]
        self.nests_changed.emit()

    def _on_mouse_pressed(self, viewer: napari.Viewer, event: Event) -> Iterator[None]:
        """Report the piece under a click, but not under the start of a drag."""
        active = viewer.layers.selection.active
        is_drawing = active is not None and active.mode != "pan_zoom"
        yield
        if is_drawing or event.type == "mouse_move" or not self._outlines.visible:
            return
        value = self._outlines.get_value(event.position, world=True)
        if value:
            self.listen()
        self.piece_clicked.emit(int(value) - 1 if value else None)

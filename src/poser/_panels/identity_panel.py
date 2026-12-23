"""Identity panel: name every animal in a group video from a few examples."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial
from pathlib import Path

import napari
import numpy as np
from napari.layers import Labels
from qtpy.QtWidgets import (
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from poser._panels.helpers.identity_animals import AnimalTable
from poser._panels.helpers.identity_jobs import Job, JobRunner
from poser._panels.helpers.identity_layers import IdentityLayers
from poser._panels.helpers.identity_pieces import PieceList
from poser.core.exceptions import IdentityError
from poser.core.identity.files import number_animals, read_mask_files, save_names
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, IdentityProgress, Masks
from poser.core.session import SessionEntry, SessionManager
from poser.core.settings import resolve_output_dir

log = logging.getLogger(__name__)

_MASK_FILES = "Mask images or files (*.png *.tif *.tiff *.npz)"


class IdentityPanel(QWidget):
    """Names every animal in a group video, from a few examples.

    The software follows each animal for as long as there is no doubt. A person names
    some of these pieces, the software learns the animals and names all other pieces,
    and the person checks the most doubtful ones.
    """

    def __init__(self, viewer: napari.Viewer, session: SessionManager) -> None:
        super().__init__()
        self._viewer = viewer
        self._session = session
        self._entry: SessionEntry | None = None
        self._opened: list[IdentityLayers] = []  # one for each recording with masks
        self._layers: IdentityLayers | None = None  # of the active recording
        self._piece: int | None = None  # the chosen one
        self._is_from_list = False  # or it was clicked in the video
        self._build_ui()
        self._connect()
        self.show_entry(session.active)

    def _build_ui(self) -> None:
        layout = _make_scrolling_layout(self)

        masks_group = QGroupBox("1. Masks")
        masks_layout = QHBoxLayout(masks_group)
        self._files_button = QPushButton("Open mask files…")
        self._layer_button = QPushButton("Use selected layer")
        self._layer_button.setToolTip(
            "Select a Labels layer in the layer list first. Every animal in one of its "
            "images needs its own number."
        )
        masks_layout.addWidget(self._files_button)
        masks_layout.addWidget(self._layer_button)
        layout.addWidget(masks_group)

        animals_group = QGroupBox("2. Animals")
        animals_layout = QVBoxLayout(animals_group)
        self._animals = AnimalTable()
        animals_layout.addWidget(self._animals)
        self._nests_button = QPushButton("Draw nests (optional)")
        self._nests_button.setCheckable(True)
        self._nests_button.setToolTip(
            "Click the corners of each hiding place and press Esc to finish it. Press "
            "this button again when all are drawn. An animal that disappears in a nest "
            "should come out of the same nest."
        )
        animals_layout.addWidget(self._nests_button)
        layout.addWidget(animals_group)

        pieces_group = QGroupBox("3. Name pieces, later check the doubtful ones")
        pieces_layout = QVBoxLayout(pieces_group)
        hint = QLabel(
            "Choose a piece here or click an animal in the video, then press its "
            "number. Enter: the name is correct. 0: take the name back."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 10px; color: grey;")
        pieces_layout.addWidget(hint)
        self._pieces = PieceList()
        pieces_layout.addWidget(self._pieces)
        layout.addWidget(pieces_group)

        names_group = QGroupBox("4. All names")
        names_layout = QVBoxLayout(names_group)
        self._train_button = QPushButton("Train and name")
        names_layout.addWidget(self._train_button)
        self._runner = JobRunner()
        names_layout.addWidget(self._runner)
        self._export_button = QPushButton("Export names and positions…")
        names_layout.addWidget(self._export_button)
        layout.addWidget(names_group)
        layout.addStretch()

    def _connect(self) -> None:
        self._files_button.clicked.connect(self._on_files_clicked)
        self._layer_button.clicked.connect(self._on_layer_clicked)
        self._animals.animals_changed.connect(self._on_animals_changed)
        self._animals.refused.connect(self._runner.say)
        self._nests_button.toggled.connect(self._on_nests_toggled)
        self._pieces.piece_chosen.connect(self._on_piece_chosen)
        self._pieces.digit_pressed.connect(self._on_digit)
        self._pieces.confirmed.connect(self._on_confirmed)
        self._train_button.clicked.connect(self._on_train_clicked)
        self._runner.busy_changed.connect(self._refresh_buttons)
        self._export_button.clicked.connect(self._on_export_clicked)

    def show_entry(self, entry: SessionEntry | None) -> None:
        """Work on this recording from now on."""
        self._nests_button.setChecked(False)
        # Remove and Load Session leave the layers of entries that are gone.
        for opened in list(self._opened):
            if not any(opened.entry is known for known in self._session.entries):
                self._close(opened)
        self._entry = entry
        self._layers = next((o for o in self._opened if o.entry is entry), None)
        self._piece = None
        self._pieces.list_pieces(self._layers.project if self._layers else None)
        saved = entry.meta.get("identity") if entry is not None else None
        log.debug(
            "Showing the animals of %s: masks open %s, saved work %s",
            entry.stem if entry is not None else None,
            self._layers is not None,
            saved is not None,
        )
        # A new recording starts with the names of the one before.
        animals = saved["animals"] if saved is not None else self._animals.animals
        self._animals.set_animals(animals)
        if self._layers is not None:
            self._runner.say("")
            self._layers.listen()
        elif entry is None or not entry.video_path:
            self._runner.say("Activate a recording with a video in the Data panel.")
        elif saved is not None and saved["examples"]:
            self._runner.say("Open the masks again to go on with this recording.")
        else:
            self._runner.say("Open mask files, or select a Labels layer and use it.")
        self._refresh()

    def _on_files_clicked(self) -> None:
        folder = str(Path(self._entry.video_path).parent)
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open the masks of this video", folder, _MASK_FILES
        )
        log.debug("%d mask files chosen: %s", len(paths), paths[:1] + paths[-1:])
        if paths:
            self._load([Path(path) for path in paths], None)

    def _on_layer_clicked(self) -> None:
        layer = self._viewer.layers.selection.active
        is_own = any(opened.owns(layer) for opened in self._opened)
        if isinstance(layer, Labels) and not is_own:
            self._load(Masks(layer.data), layer)
        else:
            self._runner.say("Select the Labels layer with your masks first.")

    def _load(self, masks: list[Path] | Masks, layer: Labels | None) -> None:
        """Find the animals and their pieces in the background."""
        entry = self._entry
        log.info("Reading the masks of %s", entry.video_path)
        self._runner.run(
            _iter_loading(masks, entry.video_path),
            partial(self._on_loaded, entry, self._animals.animals, layer),
        )

    def _on_loaded(
        self,
        entry: SessionEntry,
        animals: list[str],
        layer: Labels | None,
        pipeline: IdentityPipeline,
    ) -> None:
        """Draw the pieces, with the names that a person gave before."""
        project = IdentityProject(pipeline, animals)
        message = (
            f"Found {len(pipeline.recording):,} outlines in {len(project.length):,} "
            "pieces. Name about ten pieces per animal, from the top of the list."
        )
        saved = entry.meta.get("identity")
        if saved is not None and (lost := project.restore(saved)):
            message = (
                f"{lost} of the {len(saved['examples'])} names given before do not fit "
                "these masks. If they belong to another video, open the right ones "
                "before you name anything."
            )
        if layer is not None:
            layer.visible = False  # it would cover the colours of the animals
        self._nests_button.setChecked(False)
        for opened in [o for o in self._opened if o.entry is entry]:
            self._close(opened)
        layers = IdentityLayers(self._viewer, self._session, entry, project)
        layers.piece_clicked.connect(self._on_piece_clicked)
        layers.digit_pressed.connect(self._on_digit)
        layers.confirmed.connect(self._on_confirmed)
        layers.nests_changed.connect(partial(self._save, layers))
        self._opened.append(layers)
        if entry is not self._entry:  # another recording was opened in the meantime
            layers.hide()
        self.show_entry(self._session.active)
        self._runner.say(message)

    def _close(self, layers: IdentityLayers) -> None:
        layers.remove()
        self._opened.remove(layers)

    def _on_animals_changed(self) -> None:
        if self._layers is not None:
            self._layers.project.set_animals(self._animals.animals)
            self._save(self._layers)
            self._piece = None
            self._pieces.list_pieces(self._layers.project)
            self._refresh()
        elif self._entry is not None:
            saved = self._entry.meta.get("identity", {"examples": [], "nests": []})
            saved = {**saved, "animals": self._animals.animals}
            self._entry.meta["identity"] = saved

    def _on_nests_toggled(self, is_drawing: bool) -> None:
        if self._layers is not None:
            self._layers.draw_nests(is_drawing)

    def _on_piece_chosen(self, piece: int) -> None:
        self._layers.go_to(piece)
        self._piece, self._is_from_list = piece, True
        self._refresh()

    def _on_piece_clicked(self, piece: int | None) -> None:
        if not self.isHidden():
            self._piece, self._is_from_list = piece, False
            self._pieces.show_choice(piece)
            self._refresh()

    def _on_digit(self, digit: int) -> None:
        """Name the chosen piece, or take its name back with 0."""
        count = len(self._animals.animals)
        if digit <= count:
            self._name_piece(digit - 1)
        else:
            self._runner.say(f"There are {count} animals: press 1 to {count}, or 0.")

    def _on_confirmed(self) -> None:
        """Keep the name that the software found for the chosen piece."""
        if self._layers is not None and self._piece is not None:
            self._name_piece(self._layers.project.names.name[self._piece])

    def _name_piece(self, animal: int) -> None:
        """Remember the name of the chosen piece; -1 takes it back."""
        # A closed panel still gets the keys that are pressed in the viewer.
        if self._layers is None or self.isHidden():
            return
        # After moving the slider, nobody sees any more which piece is chosen.
        if self._piece is None or not self._layers.is_on_screen(self._piece):
            self._runner.say("Choose a piece in the list or click an animal first.")
            return
        project = self._layers.project
        try:
            if animal < 0:
                project.take_back(self._piece)
            else:
                project.give(self._piece, animal)
        except IdentityError as exc:
            self._runner.say(str(exc))
            return
        log.info("Piece %d is animal %d now", self._piece, animal)
        self._save(self._layers)
        self._refresh()
        self._runner.say("")
        if self._is_from_list:
            self._pieces.go_on()

    def _on_train_clicked(self) -> None:
        layers = self._layers
        log.info("Training on %d pieces", len(layers.project.examples))
        self._runner.run(
            layers.project.iter_training(), lambda _: self._on_trained(layers)
        )

    def _on_trained(self, layers: IdentityLayers) -> None:
        layers.show_heads()
        if doubtful := len(layers.project.list_doubtful()):
            advice = (
                f"{doubtful} of them may be wrong. Check them from the top of the "
                "list, then train again."
            )
        else:
            advice = "none looks doubtful. Now you can export them."
        self._runner.say(
            f"{layers.entry.stem}: the pieces have names now, and {advice}"
        )
        if layers is self._layers:
            self._piece = None
            self._pieces.list_pieces(layers.project)
            self._refresh()

    def _on_export_clicked(self) -> None:
        self._runner.say(_export(self, self._layers.project, self._entry.video_path))

    def _save(self, layers: IdentityLayers) -> None:
        """Keep the person's work in the session."""
        layers.entry.meta["identity"] = layers.project.to_dict()

    def _refresh(self) -> None:
        """Show the present names in the viewer, the list and the table."""
        self._refresh_buttons()
        if self._layers is not None:
            project = self._layers.project
            self._layers.refresh(self._piece)
            self._pieces.refresh(project)
            self._animals.show_examples(project.count_examples())

    def _refresh_buttons(self) -> None:
        """Offer only what is possible now."""
        has_video = self._entry is not None and bool(self._entry.video_path)
        is_free, has_masks = not self._runner.is_busy, self._layers is not None
        self._files_button.setEnabled(is_free and has_video)
        self._layer_button.setEnabled(is_free and has_video)
        self._animals.setEnabled(is_free)
        self._nests_button.setEnabled(has_masks)
        self._train_button.setEnabled(is_free and has_masks)
        self._export_button.setEnabled(is_free and has_masks)


def _make_scrolling_layout(panel: QWidget) -> QVBoxLayout:
    """Let a panel be lower than its content: two panels do not fit on a laptop."""
    content = QWidget()
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setWidget(content)
    outer = QVBoxLayout(panel)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(area)
    return QVBoxLayout(content)


def _iter_loading(masks: list[Path] | Masks, video_path: str) -> Job:
    """Read masks and find the pieces; runs in another thread."""
    yield IdentityProgress("Finding the animals in the masks", 0)
    if isinstance(masks, list):
        masks = read_mask_files(masks)
    else:  # new images, because the person can go on painting in the layer
        images = [np.asarray(image) for image in masks.images]
        images = np.stack([number_animals(image, "This layer") for image in images])
        masks = replace(masks, images=images)
    return IdentityPipeline(Recording(masks, video_path, IdentityConfig()))


def _export(parent: QWidget, project: IdentityProject, video_path: str) -> str:
    """Ask for a file, write who is where, and return what to tell the person."""
    if (project.names.name < 0).all():
        return "No animal has a name yet. Name some pieces and train first."
    name = f"{Path(video_path).name}_identity_poser_coords.h5"
    path, _ = QFileDialog.getSaveFileName(
        parent,
        "Export names and positions",
        str(resolve_output_dir("pose") / name),
        "PoseR coords (*.h5)",
    )
    log.debug("Export file chosen: %s", path or "none, dialog cancelled")
    if not path:
        return ""
    path = Path(path if path.endswith(".h5") else f"{path}.h5")
    try:
        table_path = save_names(project, path)
    except (OSError, RuntimeError) as exc:  # PyTables raises RuntimeErrors
        log.exception("Could not export the animals to %s", path)
        return f"{path.name} could not be saved: {exc}"
    log.info("Exported the animals of %s to %s", video_path, path)
    return (
        f"Saved {path.name} and {table_path.name}. Add the .h5 file in the Data panel "
        "to see every animal's track."
    )

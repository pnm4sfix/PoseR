"""The list of pieces in the Identity panel: first to name, later to check."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QListWidget, QListWidgetItem, QShortcut

from poser._panels.helpers.identity_animals import COLOURS
from poser.core.identity.project import IdentityProject


class PieceList(QListWidget):
    """The pieces of a recording, the most useful one to look at first."""

    piece_chosen = Signal(int)
    digit_pressed = Signal(int)
    confirmed = Signal()  # Enter: the name of the chosen piece is right

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(180)
        self.currentItemChanged.connect(self._on_item_chosen)
        # After moving the slider, a click on the same line goes back to the piece.
        self.itemClicked.connect(self._on_item_chosen)
        for key in (Qt.Key_Return, Qt.Key_Enter):
            self._add_shortcut(key, self.confirmed.emit)
        for digit in range(len(COLOURS) + 1):
            self._add_shortcut(str(digit), partial(self.digit_pressed.emit, digit))

    def _add_shortcut(self, key: Qt.Key | str, action: Callable[[], None]) -> None:
        """Bind a key for as long as the list has the keyboard.

        In the table of animals, digits and Enter belong to the names typed there.
        """
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.WidgetShortcut)
        # A held key would otherwise name every piece it moves on to.
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(action)

    def list_pieces(self, project: IdentityProject | None) -> None:
        """Start a new list, in the order in which the pieces should be looked at."""
        self.blockSignals(True)
        self.clear()
        if project is not None:
            for piece in project.list_doubtful().tolist():
                item = QListWidgetItem()
                item.setData(Qt.UserRole, piece)
                self.addItem(item)
            self.refresh(project)
        self.scrollToTop()
        self.blockSignals(False)

    def refresh(self, project: IdentityProject) -> None:
        """Write every line again, in the same order."""
        for row in range(self.count()):
            item = self.item(row)
            piece = item.data(Qt.UserRole)
            name = project.describe(piece) or "no name"
            tick = " ✓" if piece in project.examples else ""
            item.setText(
                f"{name}{tick} · {project.length[piece]} pictures · frames "
                f"{project.start_frame[piece]:,}–{project.end_frame[piece]:,}"
            )

    def show_choice(self, piece: int | None) -> None:
        """Mark a piece that was chosen somewhere else, if it is in the list."""
        rows = [
            r for r in range(self.count()) if self.item(r).data(Qt.UserRole) == piece
        ]
        self.blockSignals(True)
        self.setCurrentRow(rows[0] if rows else -1)
        self.blockSignals(False)

    def go_on(self) -> None:
        """Choose the next piece of the list."""
        self.setCurrentRow(min(self.currentRow() + 1, self.count() - 1))

    def _on_item_chosen(self, item: QListWidgetItem | None) -> None:
        if item is not None:
            self.piece_chosen.emit(item.data(Qt.UserRole))

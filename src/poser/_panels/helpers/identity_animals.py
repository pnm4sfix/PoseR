"""The animals of the Identity panel: their numbers, colours and names."""

from __future__ import annotations

import logging

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger(__name__)

# One colour and one digit key per animal. Colour-blind people can tell them apart
# (Okabe and Ito 2008), except that violet replaces black.
COLOURS = (
    "#e69f00",
    "#56b4e9",
    "#009e73",
    "#f0e442",
    "#0072b2",
    "#d55e00",
    "#cc79a7",
    "#9b72cf",
)
_NAME, _EXAMPLES = 1, 2
_NO_EXAMPLES = "none yet"


class AnimalTable(QWidget):
    """A table with one row per animal: its digit key, its name and its examples."""

    animals_changed = Signal()  # by the person, not by set_animals
    refused = Signal(str)  # why a name cannot be used

    def __init__(self) -> None:
        super().__init__()
        self._animals: list[str] = []
        self._build_ui()
        self._add_button.clicked.connect(self._on_add_clicked)
        self._remove_button.clicked.connect(self._on_remove_clicked)
        self._table.itemChanged.connect(self._on_item_changed)
        self.set_animals(["animal1", "animal2"])

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # Above the table, so that they stay under the pointer while it grows.
        buttons = QHBoxLayout()
        self._add_button = QPushButton("Add animal")
        self._remove_button = QPushButton("Remove last animal")
        buttons.addWidget(self._add_button)
        buttons.addWidget(self._remove_button)
        layout.addLayout(buttons)
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Key", "Name", "Examples"])
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_NAME, QHeaderView.Stretch)
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self._table)

    @property
    def animals(self) -> list[str]:
        """The names in the order of their digit keys."""
        return list(self._animals)

    def set_animals(self, animals: list[str]) -> None:
        """Show these animals instead."""
        self._animals = list(animals)
        self._table.blockSignals(True)
        self._table.setRowCount(len(animals))
        for row, name in enumerate(animals):
            key = QTableWidgetItem(str(row + 1))
            key.setBackground(QColor(COLOURS[row]))
            key.setForeground(QColor("black"))
            key.setTextAlignment(Qt.AlignCenter)
            key.setFlags(Qt.ItemIsEnabled)
            examples = QTableWidgetItem(_NO_EXAMPLES)
            examples.setFlags(Qt.ItemIsEnabled)
            self._table.setItem(row, 0, key)
            self._table.setItem(row, _NAME, QTableWidgetItem(name))
            self._table.setItem(row, _EXAMPLES, examples)
        self._table.blockSignals(False)
        # All keys are in sight at once, also those of eight animals.
        rows = sum(self._table.rowHeight(row) for row in range(len(animals)))
        header = self._table.horizontalHeader().sizeHint().height()
        self._table.setFixedHeight(header + rows + 2 * self._table.frameWidth())
        self._add_button.setEnabled(len(animals) < len(COLOURS))
        self._remove_button.setEnabled(len(animals) > 2)

    def show_examples(self, counts: list[int]) -> None:
        """Show how many pictures of each animal the person has named."""
        self._table.blockSignals(True)
        for row, count in enumerate(counts):
            text = f"{count:,} pictures" if count else _NO_EXAMPLES
            self._table.item(row, _EXAMPLES).setText(text)
        self._table.blockSignals(False)

    def _on_add_clicked(self) -> None:
        number = len(self._animals) + 1
        while f"animal{number}" in self._animals:
            number += 1
        self.set_animals([*self._animals, f"animal{number}"])
        self.animals_changed.emit()

    def _on_remove_clicked(self) -> None:
        name, row = self._animals[-1], len(self._animals) - 1
        examples = self._table.item(row, _EXAMPLES).text()
        if examples != _NO_EXAMPLES:
            answer = QMessageBox.question(
                self,
                "Remove animal",
                f"You have named {examples} of {name}. Remove it and forget them?",
            )
            if answer != QMessageBox.Yes:
                return
        self.set_animals(self._animals[:-1])
        self.animals_changed.emit()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        """Keep a new name, or put the old one back and say why."""
        name, row = item.text().strip(), item.row()
        others = self._animals[:row] + self._animals[row + 1 :]
        # The names become group names in the exported .h5 file.
        if not name or "/" in name or name in others:
            log.info("Animal %d keeps its name; %r cannot be used", row + 1, name)
            self.refused.emit(
                "Every animal needs its own name, without a slash. The old one is back."
            )
            name = self._animals[row]
        self._table.blockSignals(True)
        item.setText(name)
        self._table.blockSignals(False)
        if name != self._animals[row]:
            self._animals[row] = name
            self.animals_changed.emit()

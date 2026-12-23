"""Tests for poser._panels.helpers.identity_animals."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from poser._panels.helpers import identity_animals
from poser._panels.helpers.identity_animals import COLOURS, AnimalTable


@pytest.fixture
def table(qtbot) -> AnimalTable:
    table = AnimalTable()
    qtbot.addWidget(table)
    table.set_animals(["A1", "A2", "A3"])
    return table


def test_a_typed_name_replaces_the_old_one(table, qtbot):
    with qtbot.waitSignal(table.animals_changed):
        table._table.item(1, 1).setText("  left ear ")

    assert table.animals == ["A1", "left ear", "A3"]
    assert table._table.item(1, 1).text() == "left ear"


@pytest.mark.parametrize("name", ["", "A1", "A/2"])
def test_a_name_that_cannot_be_used_is_refused(table, qtbot, name):
    # The names become group names of the exported .h5 file.
    with qtbot.waitSignal(table.refused):
        table._table.item(1, 1).setText(name)

    assert table.animals == ["A1", "A2", "A3"]
    assert table._table.item(1, 1).text() == "A2"


def test_there_are_two_animals_or_more_and_one_colour_for_each(table):
    table._add_button.click()
    assert table.animals == ["A1", "A2", "A3", "animal4"]

    while table._add_button.isEnabled():
        table._add_button.click()
    assert len(table.animals) == len(COLOURS)

    while table._remove_button.isEnabled():
        table._remove_button.click()
    assert table.animals == ["A1", "A2"]


@pytest.mark.parametrize("letters", ["12px", "20px"])
@pytest.mark.parametrize("count", [2, 8])
def test_the_keys_of_all_animals_are_in_sight(table, qtbot, count, letters):
    # With eight calves, three keys were hidden behind a scroll bar.
    table.show()
    table.set_animals([f"calf {number}" for number in range(count)])
    table.setStyleSheet(f"* {{ font-size: {letters}; }}")  # in the settings of napari
    qtbot.wait(1)

    last = table._table.visualItemRect(table._table.item(count - 1, 0))

    assert table._table.viewport().rect().contains(last)


def test_the_table_does_not_make_the_panel_wider(table):
    # It took 230 dots away from the video. Only the buttons need their width.
    table.set_animals([f"calf {number}" for number in range(8)])

    assert table.sizeHint().width() == table.minimumSizeHint().width()


def test_only_the_person_changes_the_animals(table):
    # Showing another recording must not count as work on it.
    changed = []
    table.animals_changed.connect(lambda: changed.append(table.animals))

    table.set_animals(["B1", "B2", "B3"])
    assert changed == []

    table._remove_button.click()
    table._add_button.click()
    assert changed == [["B1", "B2"], ["B1", "B2", "animal3"]]


def test_the_number_of_examples_is_shown(table):
    table.show_examples([0, 31, 1200])

    texts = [table._table.item(row, 2).text() for row in range(3)]
    assert texts == ["none yet", "31 pictures", "1,200 pictures"]


@pytest.mark.parametrize(("answer", "left"), [("Yes", 2), ("No", 3)])
def test_an_animal_with_examples_is_removed_only_after_a_question(
    table, monkeypatch, answer, left
):
    # One wrong click deleted every name that the person had given to the animal.
    asked = []
    boxes = SimpleNamespace(
        Yes="Yes", question=lambda *args: asked.append(args[-1]) or answer
    )
    monkeypatch.setattr(identity_animals, "QMessageBox", boxes)
    table.show_examples([10, 0, 31])

    table._remove_button.click()

    assert asked == ["You have named 31 pictures of A3. Remove it and forget them?"]
    assert len(table.animals) == left

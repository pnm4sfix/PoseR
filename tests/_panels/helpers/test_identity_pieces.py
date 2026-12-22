"""Tests for poser._panels.helpers.identity_pieces."""

from __future__ import annotations

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QShortcut

from poser._panels.helpers.identity_pieces import PieceList
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import Masks

from ...conftest import FRAME_STEP


@pytest.fixture
def project(cage) -> IdentityProject:
    masks = cage.masks.copy()
    masks[10:][masks[10:] == 1] = 0  # the first animal hides after 10 moments
    masks[30:][masks[30:] == 2] = 0
    recording = Recording(Masks(masks), cage.video_path, frames_per_moment=FRAME_STEP)
    return IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])


@pytest.fixture
def pieces(qtbot, project) -> PieceList:
    pieces = PieceList()
    qtbot.addWidget(pieces)
    pieces.list_pieces(project)
    return pieces


def _lines(pieces: PieceList) -> list[str]:
    return [pieces.item(row).text() for row in range(pieces.count())]


def test_the_longest_piece_comes_first(pieces):
    assert _lines(pieces) == [
        "no name · 40 pictures · frames 0–312",
        "no name · 30 pictures · frames 0–232",
        "no name · 10 pictures · frames 0–72",
    ]


def test_named_pieces_stay_in_the_list_with_a_tick(pieces, project):
    project.pipeline.names.name[0] = 2
    project.pipeline.names.confidence[0] = 0.9
    project.give(1, 0)

    pieces.refresh(project)

    assert _lines(pieces)[1:] == [
        "A1 ✓ · 30 pictures · frames 0–232",
        "A3 0.90 · 10 pictures · frames 0–72",
    ]


def test_a_new_list_is_shown_from_its_top(pieces, project):
    # After a training the most doubtful pieces are at the top, but the list stayed
    # where the person had scrolled to.
    pieces.setMinimumHeight(0)
    pieces.resize(200, 30)  # room for one line
    pieces.show()
    pieces.scrollToBottom()
    assert pieces.verticalScrollBar().value() > 0

    pieces.list_pieces(project)

    assert pieces.verticalScrollBar().value() == 0


def test_going_on_chooses_the_next_piece_until_the_end(pieces):
    chosen = []
    pieces.piece_chosen.connect(chosen.append)

    for _ in range(5):
        pieces.go_on()

    assert chosen == [2, 1, 0]


def test_a_piece_chosen_in_the_viewer_is_marked_without_an_echo(pieces):
    chosen = []
    pieces.piece_chosen.connect(chosen.append)

    pieces.show_choice(1)
    assert pieces.currentRow() == 1

    pieces.show_choice(None)
    assert pieces.currentRow() == -1
    assert chosen == []


def test_a_click_on_the_same_line_goes_back_to_the_piece(pieces):
    # After moving the slider, the chosen line could not be chosen again.
    chosen = []
    pieces.setCurrentRow(1)
    pieces.piece_chosen.connect(chosen.append)

    pieces.itemClicked.emit(pieces.item(1))

    assert chosen == [1]


def test_only_the_list_takes_the_digits_and_enter(pieces):
    # In the table of animals they belong to a name such as 217.
    digits, confirmed = [], []
    pieces.digit_pressed.connect(digits.append)
    pieces.confirmed.connect(lambda: confirmed.append(True))
    shortcuts = {s.key().toString(): s for s in pieces.findChildren(QShortcut)}

    shortcuts["0"].activated.emit()
    shortcuts["8"].activated.emit()
    shortcuts["Return"].activated.emit()

    assert digits == [0, 8]
    assert confirmed == [True]
    assert all(s.context() == Qt.WidgetShortcut for s in shortcuts.values())
    assert not any(s.autoRepeat() for s in shortcuts.values())

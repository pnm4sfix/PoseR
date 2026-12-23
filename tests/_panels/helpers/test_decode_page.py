"""Tests for poser._panels.helpers.decode_page."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from poser._panels.helpers import decode_page
from poser._panels.helpers.decode_page import DecodePage, _FileResult
from poser.core.session import SessionManager
from poser.core.settings import settings

from ..conftest import Dialogs


class _StubInference:
    """Stands in for Inference: two frames of class 1, recording where each saves."""

    n_frames = 2

    def __init__(self, individuals: list[str]) -> None:
        self.individuals = individuals
        self.saved: list[Path] = []

    def input_load(self, path, coords_data):
        return "stub pose"

    def individual_select(self, name):
        pass

    def input_adapt(self):
        return []

    def iter_predictions(self, batch_size=64):
        self.batch_size = batch_size
        yield np.array([1, 1])

    def predictions_save(self, predictions, path):
        self.saved.append(path)
        return path


def _page(session: SessionManager) -> SimpleNamespace:
    """A stand-in page with a decoder loaded, whose _run records what it was asked."""
    page = SimpleNamespace(
        _session=session,
        _checkpoint=Path("decoder.ckpt"),
        _status=SimpleNamespace(append=lambda text: None),
        runs=[],
    )
    page._run = lambda entries, outputs: page.runs.append((entries, outputs))
    return page


def _predict(
    entries, outputs, individuals=("ind1",)
) -> tuple[SimpleNamespace, list[_FileResult]]:
    """Run the page's worker on a stub decoder and keep one result per animal."""
    page = SimpleNamespace(_inference=_StubInference(list(individuals)))
    items = DecodePage._predict(page, entries, outputs)
    return page, [item for item in items if isinstance(item, _FileResult)]


def test_predict_asks_for_a_file_starting_in_data_predictions(tmp_path, monkeypatch):
    # Predictions used to land beside the pose file, under a fixed name.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "fish1.npy"))
    monkeypatch.setattr(decode_page, "QFileDialog", dialogs)
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    page = _page(session)

    DecodePage._on_predict_clicked(page)

    expected = tmp_path / "data" / "predictions" / "rec_DLC_predictions.npy"
    assert dialogs.opened == [expected]
    assert page.runs == [([session.active], [tmp_path / "fish1.npy"])]


def test_predict_all_saves_each_file_in_the_chosen_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "out"))
    monkeypatch.setattr(decode_page, "QFileDialog", dialogs)
    session = SessionManager()
    session.add(tmp_path / "a_DLC.h5")
    session.add(tmp_path / "b_DLC.h5")
    page = _page(session)

    DecodePage._on_predict_all_clicked(page)

    assert dialogs.opened == [tmp_path / "data" / "predictions"]
    [(_, outputs)] = page.runs
    assert outputs == [
        tmp_path / "out" / "a_DLC_predictions.npy",
        tmp_path / "out" / "b_DLC_predictions.npy",
    ]


def test_no_dialog_opens_before_a_decoder_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    dialogs = Dialogs(answer=str(tmp_path / "fish1.npy"))
    monkeypatch.setattr(decode_page, "QFileDialog", dialogs)
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    page = _page(session)
    page._checkpoint = None

    DecodePage._on_predict_clicked(page)

    assert dialogs.opened == []
    assert page.runs == []


def test_predictions_are_saved_where_the_user_chose(tmp_path):
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    output = tmp_path / "fish1.npy"

    page, (result,) = _predict(session.entries, [output])

    assert result.error is None
    assert result.saved_path == output
    assert page._inference.saved == [output]


def test_predict_decodes_as_many_windows_at_once_as_the_settings_say(
    tmp_path, monkeypatch
):
    # Always 64, so a user whose GPU ran out of memory could not lower it.
    monkeypatch.setattr(settings, "inference_batch_size", 4)
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")

    page, _ = _predict(session.entries, [tmp_path / "fish1.npy"])

    assert page._inference.batch_size == 4


def test_second_file_with_the_same_predictions_name_is_refused(tmp_path):
    # Pose files called rec_DLC.h5 in two folders map to one predictions file
    # in the chosen folder, so the second would silently replace the first.
    session = SessionManager()
    session.add(tmp_path / "day1" / "rec_DLC.h5")
    session.add(tmp_path / "day2" / "rec_DLC.h5")
    output = tmp_path / "rec_DLC_predictions.npy"

    page, (first, second) = _predict(session.entries, [output, output])

    assert first.error is None
    assert "rec_DLC_predictions.npy" in str(second.error)
    assert page._inference.saved == [output]


def test_each_animal_of_a_file_gets_its_own_predictions_file(tmp_path):
    session = SessionManager()
    session.add(tmp_path / "rec.h5")
    output = tmp_path / "rec_predictions.npy"

    # DeepLabCut lets an animal have a name that no file can have.
    page, results = _predict(session.entries, [output], individuals=("fish1", "fish/2"))

    assert page._inference.saved == [
        tmp_path / "rec_fish1_predictions.npy",
        tmp_path / "rec_fish_2_predictions.npy",
    ]
    assert [result.prefix for result in results] == ["rec.h5, fish1", "rec.h5, fish/2"]


def test_an_animal_does_not_replace_the_predictions_of_another_file(tmp_path):
    # rec.h5 with animals "a" and "b" writes rec_a_predictions.npy, as rec_a.h5 does.
    session = SessionManager()
    session.add(tmp_path / "rec_a.h5")
    session.add(tmp_path / "rec.h5")
    outputs = [tmp_path / "rec_a_predictions.npy", tmp_path / "rec_predictions.npy"]
    page = SimpleNamespace(_inference=_StubInference(["ind1"]))
    items = DecodePage._predict(page, session.entries, outputs)

    results = []
    for item in items:
        if isinstance(item, _FileResult):
            results.append(item)
            page._inference.individuals = ["a", "b"]  # of the second file

    assert "rec_a_predictions.npy" in str(results[-1].error)
    assert page._inference.saved == outputs[:1]


def test_the_other_panels_get_the_first_animal(tmp_path):
    session = SessionManager()
    session.add(tmp_path / "rec.h5")
    session.activate(0)
    sent = []
    page, results = _predict(
        session.entries, [tmp_path / "rec.npy"], individuals=("fish1", "fish2")
    )
    page._session = session
    page._checkpoint = Path("decoder.ckpt")
    status = []
    page._status = SimpleNamespace(append=status.append)
    page.predictions_ready = SimpleNamespace(emit=lambda *args: sent.append(args))

    for result in results:
        DecodePage._show_file_result(page, result)

    assert len(sent) == 1
    assert page._shown is results[0]
    assert "panels show fish1, the first animal" in "\n".join(status)


def test_saved_predictions_are_logged_with_their_full_path(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    output = tmp_path / "fish1.npy"

    _predict(session.entries, [output])

    [record] = [r for r in caplog.records if "Saved predictions" in r.getMessage()]
    assert record.name == "poser._panels.helpers.decode_page"
    assert record.levelno == logging.INFO
    assert f"rec_DLC.h5 to {output} and its .csv (2 frames)" in record.getMessage()


def test_decoded_classes_are_logged_as_they_go_to_the_ethogram(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    sent = []
    page = SimpleNamespace(
        _session=session,
        _checkpoint=Path("decoder.ckpt"),
        _status=SimpleNamespace(append=lambda text: None),
        predictions_ready=SimpleNamespace(emit=lambda *args: sent.append(args)),
    )
    result = _FileResult(
        session.active,
        "rec_DLC.h5",
        predictions=np.array([0, 1, 1]),
        saved_path=tmp_path / "rec_DLC_predictions.npy",
    )

    DecodePage._show_file_result(page, result)

    [decoded] = [r for r in caplog.records if "Decoded rec_DLC.h5" in r.getMessage()]
    assert decoded.name == "poser._panels.helpers.decode_page"
    assert decoded.levelno == logging.INFO
    assert "3 frames, frames per class {0: 1, 1: 2}" in decoded.getMessage()
    [handed_over] = [r for r in caplog.records if "Ethogram" in r.getMessage()]
    assert handed_over.name == "poser._panels.helpers.decode_page"
    assert handed_over.levelno == logging.INFO
    assert len(sent) == 1


def test_predict_without_a_decoder_logs_why_nothing_ran(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(decode_page, "QFileDialog", Dialogs(answer=""))
    session = SessionManager()
    session.add(tmp_path / "rec_DLC.h5")
    session.activate(0)
    page = _page(session)
    page._checkpoint = None

    DecodePage._on_predict_clicked(page)

    [record] = [r for r in caplog.records if "no decoder checkpoint" in r.getMessage()]
    assert record.name == "poser._panels.helpers.decode_page"
    assert record.levelno == logging.WARNING

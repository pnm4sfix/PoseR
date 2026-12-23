"""Tests for poser._panels.train_panel."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from poser._panels import train_panel
from poser._panels.train_panel import TrainPanel
from poser.core.session import SessionManager
from poser.core.settings import settings


class _Label:
    """Stands in for the QLabel that lists the chosen files."""

    def setText(self, text: str) -> None:
        self.text = text


@pytest.fixture
def session_panel(qtbot, tmp_path, monkeypatch):
    """A panel on a session of 10-frame recordings; panel.said records its messages."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    session = SessionManager()
    session.behaviour_labels = {0: "other", 1: "swim", 4: "turn"}
    zeros = np.zeros((3, 10))  # (V, T)
    for name, bout in (
        ("done", {"start": 2, "end": 5, "label": 1}),
        ("bare", {"start": 2, "end": 5}),
        ("pending", {"start": 2, "end": 5, "label": 1}),
    ):
        entry = session.add(str(tmp_path / f"{name}.h5"))
        entry.coords_data = {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}
        entry.bouts = [bout]
    session.mark_done(0)
    session.mark_done(1)
    panel = TrainPanel(SimpleNamespace(), session=session)
    qtbot.addWidget(panel)
    panel.said = []
    boxes = {
        kind: lambda *args: panel.said.append(args[2]) or panel.answer
        for kind in ("information", "warning", "critical", "question")
    }
    panel.answer = 1
    monkeypatch.setattr(
        train_panel, "QMessageBox", SimpleNamespace(Yes=1, No=2, **boxes)
    )
    return panel


def _use_session_files(panel: TrainPanel, qtbot) -> None:
    panel._btn_use_session.click()
    qtbot.waitUntil(panel._btn_use_session.isEnabled, timeout=10_000)


def test_use_session_files_trains_on_the_labels_of_done_entries(
    session_panel, qtbot, tmp_path, caplog
):
    # It handed over the pose files, which hold no labels, so training always failed.
    caplog.set_level(logging.INFO, logger="poser")
    training = tmp_path / "data" / "training"

    _use_session_files(session_panel, qtbot)

    assert session_panel._training_files == [training / "done_pose.npy"]
    assert np.load(training / "done_labels.npy").tolist()[:6] == [0, 0, 1, 1, 1, 0]
    assert session_panel._file_list_label.text() == "1 file(s): done_pose.npy"
    assert session_panel._num_class_spin.value() == 5  # labels 0 to 4
    [message] = session_panel.said
    assert str(training) in message
    assert "bare: no bout is labelled" in message
    [record] = [r for r in caplog.records if "Training files set" in r.getMessage()]
    assert record.levelno == logging.INFO
    assert record.getMessage().endswith(f"{training / 'done_pose.npy'}")


def test_training_files_of_an_earlier_day_are_replaced_only_after_a_question(
    session_panel, qtbot, tmp_path
):
    saved = tmp_path / "data" / "training" / "done_pose.npy"
    saved.parent.mkdir(parents=True)
    saved.write_text("saved before")
    session_panel.answer = 2  # No

    _use_session_files(session_panel, qtbot)

    [question] = session_panel.said
    assert question == "done_pose.npy already exists. Replace it and its labels?"
    assert saved.read_text() == "saved before"
    assert session_panel._training_files == []
    assert session_panel._file_list_label.text() == "No files selected."


def test_use_session_files_without_any_label_says_what_to_do(session_panel, qtbot):
    session_panel._session.entries[0].bouts = []

    _use_session_files(session_panel, qtbot)

    [message] = session_panel.said
    assert "done: no bout is labelled" in message
    assert "Annotation panel" in message
    assert session_panel._training_files == []


def test_training_runs_are_written_under_data_runs(tmp_path, monkeypatch):
    # They used to go to poser_runs/ beside the first training file.
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    launched = []
    monkeypatch.setattr(
        train_panel,
        "subprocess",
        SimpleNamespace(
            Popen=lambda cmd, **kwargs: launched.append(cmd), PIPE=-1, STDOUT=-2
        ),
    )
    monkeypatch.setattr(
        train_panel,
        "threading",
        SimpleNamespace(Thread=lambda **kwargs: SimpleNamespace(start=lambda: None)),
    )
    panel = SimpleNamespace(
        _training_files=[tmp_path / "training" / "rec_pose.npy"],
        _training_proc=None,
        _epochs_spin=SimpleNamespace(value=lambda: 1),
        _run_name_edit=SimpleNamespace(text=lambda: "run"),
        _num_class_spin=SimpleNamespace(value=lambda: 2),
        _config_path=None,
        _auto_lr_cb=SimpleNamespace(isChecked=lambda: False),
        _log_text=SimpleNamespace(clear=lambda: None),
        _log_signal=SimpleNamespace(emit=lambda text: None),
        _btn_train=SimpleNamespace(setEnabled=lambda enabled: None),
        _btn_stop=SimpleNamespace(setEnabled=lambda enabled: None),
        _stream_output=lambda: None,
    )

    TrainPanel._on_start_training(panel)

    [cmd] = launched
    assert cmd[cmd.index("--output") + 1] == str(tmp_path / "data" / "runs")


def test_launching_training_logs_its_command(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(
        train_panel,
        "subprocess",
        SimpleNamespace(Popen=lambda cmd, **kwargs: None, PIPE=-1, STDOUT=-2),
    )
    monkeypatch.setattr(
        train_panel,
        "threading",
        SimpleNamespace(Thread=lambda **kwargs: SimpleNamespace(start=lambda: None)),
    )
    panel = SimpleNamespace(
        _training_files=[tmp_path / "training" / "rec_pose.npy"],
        _training_proc=None,
        _epochs_spin=SimpleNamespace(value=lambda: 1),
        _run_name_edit=SimpleNamespace(text=lambda: "run"),
        _num_class_spin=SimpleNamespace(value=lambda: 2),
        _config_path=None,
        _auto_lr_cb=SimpleNamespace(isChecked=lambda: False),
        _log_text=SimpleNamespace(clear=lambda: None),
        _log_signal=SimpleNamespace(emit=lambda text: None),
        _btn_train=SimpleNamespace(setEnabled=lambda enabled: None),
        _btn_stop=SimpleNamespace(setEnabled=lambda enabled: None),
        _stream_output=lambda: None,
    )

    TrainPanel._on_start_training(panel)

    [record] = [r for r in caplog.records if "Training launched" in r.getMessage()]
    assert record.name == "poser._panels.train_panel"
    assert record.levelno == logging.INFO
    message = record.getMessage()
    assert f"train {tmp_path / 'training' / 'rec_pose.npy'} --epochs 1" in message
    assert f"--output {tmp_path / 'data' / 'runs'}" in message


def test_starting_without_training_files_logs_why_nothing_ran(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    warned = []
    monkeypatch.setattr(
        train_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: warned.append(args)),
    )
    panel = SimpleNamespace(_training_files=[], _training_proc=None, _config_path=None)

    TrainPanel._on_start_training(panel)

    [record] = [r for r in caplog.records if "no training files" in r.getMessage()]
    assert record.name == "poser._panels.train_panel"
    assert record.levelno == logging.WARNING
    assert len(warned) == 1


def test_a_schema_with_a_removed_label_sets_num_class_past_its_highest_index(
    tmp_path, monkeypatch
):
    # Removing a behaviour label leaves a gap, so counting the names gave too few.
    for name in ("fish1_pose.npy", "fish1_labels.npy"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "fish1_schema.json").write_text('{"0": "other", "3": "swim"}')
    monkeypatch.setattr(
        train_panel,
        "QFileDialog",
        SimpleNamespace(getExistingDirectory=lambda *args: str(tmp_path)),
    )
    chosen = []
    panel = SimpleNamespace(
        _config_path=None,
        _file_list_label=_Label(),
        _num_class_spin=SimpleNamespace(
            setValue=chosen.append, value=lambda: chosen[-1]
        ),
        _log_signal=SimpleNamespace(emit=lambda text: None),
    )
    panel._update_file_label = lambda: TrainPanel._update_file_label(panel)
    panel._set_num_classes = lambda files: TrainPanel._set_num_classes(panel, files)

    TrainPanel._on_add_numpy_folder(panel)

    assert chosen == [4]  # labels 0 to 3


def test_num_classes_counts_the_behaviours_of_every_recording(
    qtbot, tmp_path, monkeypatch
):
    # Only the names of the first recording were read, so a behaviour that was added
    # later was missing.
    schemas = {
        "fish1": '{"0": "other", "1": "swim", "2": "turn"}',
        "fish2": '{"0": "other", "1": "turn", "2": "swim", "3": "rest"}',
        "fish3": '{"0": "other", "1": "swim", "3": "burst"}',
    }
    for stem, schema in schemas.items():
        (tmp_path / f"{stem}_pose.npy").write_bytes(b"")
        (tmp_path / f"{stem}_labels.npy").write_bytes(b"")
        (tmp_path / f"{stem}_schema.json").write_text(schema)
    monkeypatch.setattr(
        train_panel,
        "QFileDialog",
        SimpleNamespace(getExistingDirectory=lambda *args: str(tmp_path)),
    )
    panel = TrainPanel(SimpleNamespace(), session=SessionManager())
    qtbot.addWidget(panel)

    panel._on_add_numpy_folder()

    assert panel._num_class_spin.value() == 5  # other, swim, turn, rest and burst

    # Names listed in the config win over those of the recordings, as in training.
    config = tmp_path / "decoder_config.yml"
    config.write_text("behaviour_schema: {labels: {0: other, 1: swim, 2: turn}}")
    panel._config_path = config
    panel._on_add_numpy_folder()

    assert panel._num_class_spin.value() == 3

    # The files may also be there before the config.
    config.write_text("behaviour_schema: {labels: {0: other, 1: swim}}")
    _browse_config(panel, monkeypatch, config)

    assert panel._num_class_spin.value() == 2


def test_num_classes_leaves_out_the_classes_to_ignore(qtbot, tmp_path, monkeypatch):
    panel = TrainPanel(SimpleNamespace(), session=SessionManager())
    qtbot.addWidget(panel)
    config = tmp_path / "decoder_config.yml"
    config.write_text(
        "data: {labels_to_ignore: [unclassified]}\n"
        "behaviour_schema: {labels: {0: other, 1: swim, 2: turn, 3: unclassified}}\n"
    )

    _browse_config(panel, monkeypatch, config)

    assert panel._num_class_spin.value() == 3


def _browse_config(panel: TrainPanel, monkeypatch, path) -> list[str]:
    """Choose the file with Browse config YAML and return what a message box said."""
    said = []
    monkeypatch.setattr(
        train_panel,
        "QFileDialog",
        SimpleNamespace(getOpenFileName=lambda *args: (str(path), "")),
    )
    monkeypatch.setattr(
        train_panel,
        "QMessageBox",
        SimpleNamespace(warning=lambda *args: said.append(args[-1])),
    )
    panel._on_browse_config()
    return said


def _boxes(panel: TrainPanel) -> tuple[int, int, str]:
    return (
        panel._epochs_spin.value(),
        panel._num_class_spin.value(),
        panel._run_name_edit.text(),
    )


def test_a_chosen_config_fills_the_boxes_it_has_values_for(
    qtbot, tmp_path, monkeypatch
):
    # The boxes kept 200, 2 and run_01, and those replaced what the config says.
    panel = TrainPanel(SimpleNamespace(), session=SessionManager())
    qtbot.addWidget(panel)
    config = tmp_path / "decoder_config.yml"
    config.write_text(
        "model: {num_class: 4}\ntrainer: {max_epochs: 50}\nrun_name: night_fish\n"
    )

    assert _browse_config(panel, monkeypatch, config) == []
    assert _boxes(panel) == (50, 4, "night_fish")

    config.write_text("trainer: {max_epochs: 7}\n")
    _browse_config(panel, monkeypatch, config)
    assert _boxes(panel) == (7, 4, "night_fish")
    assert panel._config_path == config

    # The two older layouts were read as naming 200 epochs and 2 classes.
    for text, epochs, classes in (
        ("layout: auto\nT: 10\n", 7, 4),
        ("layout: auto\nnum_class: 5\nmax_epochs: 8\n", 8, 5),
        ("data_cfg: {V: 5, T: 10}\ntrain_cfg: {accelerator: cpu}\n", 8, 5),
        ("data_cfg: {numLabels: 6}\ntrain_cfg: {max_epochs: 9}\n", 9, 6),
    ):
        config.write_text(text)
        _browse_config(panel, monkeypatch, config)
        assert _boxes(panel) == (epochs, classes, "night_fish"), text


@pytest.mark.parametrize(
    "text", ["model: [", "model: {num_class: many}", "- 1\n- 2", "data_cfg: 5", None]
)
def test_a_config_that_cannot_be_read_changes_nothing(
    qtbot, tmp_path, monkeypatch, text
):
    panel = TrainPanel(SimpleNamespace(), session=SessionManager())
    qtbot.addWidget(panel)
    before = _boxes(panel), panel._cfg_label.text()
    config = tmp_path / "broken.yml"
    if text is not None:  # None: the file is gone
        config.write_text(text)

    [message] = _browse_config(panel, monkeypatch, config)

    assert "broken.yml cannot be used" in message
    assert panel._config_path is None
    assert (_boxes(panel), panel._cfg_label.text()) == before

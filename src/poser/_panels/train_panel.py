"""
_panels/train_panel.py
~~~~~~~~~~~~~~~~~~~~~~
Train Panel — launches model training via the CLI in a background subprocess.

The training process runs completely outside the napari event loop, keeping
the GUI fully responsive.  A live log readout streams subprocess stdout.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import List, Optional

import napari
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from poser.core.schemas.training import BehaviourSchema, TrainingConfig
from poser.core.session import SessionManager
from poser.core.settings import resolve_output_dir
from poser.core.training_files import (
    TrainingPlan,
    plan_training_files,
    save_planned_files,
)

log = logging.getLogger(__name__)


class TrainPanel(QWidget):
    """Napari dock widget for launching behaviour decoder training.

    Parameters
    ----------
    viewer:
        The running ``napari.Viewer`` instance.
    session:
        Shared :class:`~poser.core.session.SessionManager`.
    """

    _log_signal = Signal(str)
    _done_signal = Signal(int)   # exit code

    def __init__(
        self,
        viewer: napari.Viewer,
        session: Optional[SessionManager] = None,
    ):
        super().__init__()
        self._viewer = viewer
        self._session = session or SessionManager(viewer=viewer)
        self._training_proc: Optional[subprocess.Popen] = None
        self._training_files: List[Path] = []
        self._config_path: Optional[Path] = None

        self._build_ui()
        self._log_signal.connect(self._on_log)
        self._done_signal.connect(self._on_training_done)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        # ── Training data ─────────────────────────────────────────────
        data_grp = QGroupBox("Training Data")
        data_lay = QVBoxLayout(data_grp)

        btn_add_files = QPushButton("Add labelled HDF5 files…")
        btn_add_files.clicked.connect(self._on_add_files)
        data_lay.addWidget(btn_add_files)

        btn_add_numpy = QPushButton("Add numpy training folder…")
        btn_add_numpy.clicked.connect(self._on_add_numpy_folder)
        data_lay.addWidget(btn_add_numpy)

        self._btn_use_session = QPushButton("Use session files (done only)")
        self._btn_use_session.clicked.connect(self._on_use_session_files)
        data_lay.addWidget(self._btn_use_session)

        self._file_list_label = QLabel("No files selected.")
        self._file_list_label.setStyleSheet("font-size: 10px; color: grey;")
        self._file_list_label.setWordWrap(True)
        data_lay.addWidget(self._file_list_label)

        root.addWidget(data_grp)

        # ── Config ────────────────────────────────────────────────────
        cfg_grp = QGroupBox("Training Config")
        cfg_lay = QVBoxLayout(cfg_grp)

        btn_browse_cfg = QPushButton("Browse config YAML…")
        btn_browse_cfg.clicked.connect(self._on_browse_config)
        cfg_lay.addWidget(btn_browse_cfg)

        self._cfg_label = QLabel("Using defaults (no config loaded).")
        self._cfg_label.setStyleSheet("font-size: 10px; color: grey;")
        self._cfg_label.setWordWrap(True)
        cfg_lay.addWidget(self._cfg_label)

        # Quick override: epochs
        epochs_row = QHBoxLayout()
        epochs_row.addWidget(QLabel("Max epochs:"))
        self._epochs_spin = QSpinBox()
        self._epochs_spin.setRange(1, 10000)
        self._epochs_spin.setValue(200)
        epochs_row.addWidget(self._epochs_spin)
        cfg_lay.addLayout(epochs_row)

        # Quick override: num_class
        class_row = QHBoxLayout()
        class_row.addWidget(QLabel("Num classes:"))
        self._num_class_spin = QSpinBox()
        self._num_class_spin.setRange(2, 100)
        self._num_class_spin.setValue(2)
        self._num_class_spin.setToolTip(
            "Number of behaviour classes (auto-set when loading a numpy folder with a schema.json)."
        )
        class_row.addWidget(self._num_class_spin)
        cfg_lay.addLayout(class_row)

        # Run name
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Run name:"))
        self._run_name_edit = QLineEdit("run_01")
        name_row.addWidget(self._run_name_edit)
        cfg_lay.addLayout(name_row)

        self._auto_lr_cb = QCheckBox("Auto LR-find before training")
        cfg_lay.addWidget(self._auto_lr_cb)

        root.addWidget(cfg_grp)

        # ── Controls ──────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self._btn_train = QPushButton("▶  Start Training")
        self._btn_train.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self._btn_train.clicked.connect(self._on_start_training)
        btn_row.addWidget(self._btn_train)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._on_stop_training)
        btn_row.addWidget(self._btn_stop)

        root.addLayout(btn_row)

        # ── Log ───────────────────────────────────────────────────────
        log_grp = QGroupBox("Training Log")
        log_lay = QVBoxLayout(log_grp)

        self._log_text = QTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setFixedHeight(200)
        log_lay.addWidget(self._log_text)

        root.addWidget(log_grp)
        root.addStretch()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_add_numpy_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder with numpy training data", ""
        )
        if not folder:
            log.debug("Numpy training folder dialog cancelled")
            return
        folder = Path(folder)
        pose_files = sorted(folder.glob("*_pose.npy"))
        paired = []
        for pf in pose_files:
            stem = pf.stem[: -len("_pose")]
            lf = folder / f"{stem}_labels.npy"
            if lf.exists():
                paired.append(pf)
        log.debug(
            "Found %d *_pose.npy file(s) in %s, %d with a matching *_labels.npy",
            len(pose_files),
            folder,
            len(paired),
        )

        if not paired:
            log.warning(
                "No *_pose.npy / *_labels.npy pairs in %s; training files unchanged",
                folder,
            )
            QMessageBox.warning(
                self, "No data found",
                f"No matching *_pose.npy / *_labels.npy pairs found in:\n{folder}",
            )
            return

        self._training_files = paired
        self._update_file_label()
        log.info(
            "Training files set to %d numpy pair(s) in %s: %s",
            len(paired),
            folder,
            ", ".join(pf.name for pf in paired),
        )
        self._set_num_classes(paired)

    def _set_num_classes(self, files: list[Path]) -> None:
        """Count the behaviours of *_pose.npy files the way training numbers them.

        Without names in the config or beside the files, the box stays as it is.
        """
        try:
            schemas = [BehaviourSchema.from_recording(pf) for pf in files]
            schemas = [schema for schema in schemas if schema is not None]
            labels = BehaviourSchema.merge(schemas).labels if schemas else {}
            if self._config_path:
                config = TrainingConfig.from_yaml(self._config_path)
                labels = config.behaviour_schema.labels or labels
                ignored = config.data.labels_to_ignore
                labels = {i: name for i, name in labels.items() if name not in ignored}
        except Exception:
            log.debug(
                "Could not read the class count from %s; num_class unchanged",
                files,
                exc_info=True,
            )
            return
        # A removed label leaves a gap, so classes run to the highest index.
        n = max(labels, default=0) + 1
        if n >= 2:
            self._num_class_spin.setValue(n)
            self._log_signal.emit(
                f"[INFO] num_class set to {n}: {', '.join(labels.values())}"
            )
            log.info("num_class set to %d from the names of the files: %s", n, labels)

    def _on_add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select labelled HDF5 files", "",
            "HDF5 files (*.h5 *.hdf5);;All files (*)"
        )
        log.debug("Labelled HDF5 files dialog: %d file(s) chosen", len(files))
        if files:
            self._training_files = [Path(f) for f in files]
            self._update_file_label()
            log.info(
                "Training files set to %d HDF5 file(s): %s",
                len(files),
                ", ".join(files),
            )

    def _on_use_session_files(self) -> None:
        done = [e for e in self._session.entries if e.status == "done"]
        log.debug(
            "Use session files clicked: %d of %d session files are marked done",
            len(done),
            len(self._session.entries),
        )
        if not done:
            log.warning(
                "Use session files clicked with no file marked done; "
                "training files unchanged"
            )
            QMessageBox.information(self, "No done files",
                                    "Mark files as 'done' in the Data panel first.")
            return
        self._run_worker(plan_training_files, done, then=self._on_files_planned)

    def _on_files_planned(self, plan: TrainingPlan) -> None:
        left_out = "".join(f"\n  {line}" for line in plan.left_out)
        if not plan.animals:
            log.warning("No done file has usable labels; training files unchanged")
            QMessageBox.warning(
                self,
                "Nothing to train on",
                f"None of the files marked done can be used:{left_out}\n\n"
                "Label their bouts in the Annotation panel, and check that their pose "
                "files are where they were.",
            )
            return
        out = resolve_output_dir("training")
        names = [f"{stem}_pose.npy" for stem in plan.animals]
        taken = [name for name in names if (out / name).exists()]
        if taken:
            one = len(taken) == 1
            reply = QMessageBox.question(
                self,
                "Replace files",
                f"{', '.join(taken)} already {'exists' if one else 'exist'}. "
                f"Replace {'it and its' if one else 'them and their'} labels?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                log.debug("Use session files cancelled: %s exist", taken)
                return
        self._run_worker(
            save_planned_files,
            plan,
            dict(self._session.behaviour_labels),
            out,
            then=partial(self._on_files_saved, left_out),
        )

    def _on_files_saved(self, left_out: str, files: list[Path]) -> None:
        self._training_files = files
        self._update_file_label()
        self._set_num_classes(files)
        log.info(
            "Training files set to %d animal(s) of done session files: %s",
            len(files),
            ", ".join(str(p) for p in files),
        )
        names = "".join(f"\n  {file.name}" for file in files)
        QMessageBox.information(
            self,
            "Ready to train",
            f"Saved the labelled poses to {files[0].parent}:{names}"
            + (f"\n\nNot used:{left_out}" if left_out else ""),
        )

    def _run_worker(self, function: Callable, *args, then: Callable) -> None:
        """Run function off the UI thread and pass what it returns to then."""

        def finish(result: object) -> None:
            self._btn_use_session.setEnabled(True)
            then(result)  # may start the next worker, which disables the button again

        self._btn_use_session.setEnabled(False)
        worker = thread_worker(function)(*args)
        worker.returned.connect(finish)
        worker.errored.connect(self._on_worker_errored)
        self._worker = worker
        worker.start()

    def _on_worker_errored(self, exc: Exception) -> None:
        self._btn_use_session.setEnabled(True)
        log.error("Could not save the session files for training", exc_info=exc)
        QMessageBox.critical(self, "Export failed", str(exc))

    def _on_browse_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select config YAML", "", "YAML (*.yml *.yaml)"
        )
        log.debug("Config YAML dialog: %s", path or "cancelled")
        if not path:
            return
        try:
            config = TrainingConfig.from_yaml(path)
        except Exception as exc:
            log.exception("Cannot read the training config %s", path)
            QMessageBox.warning(
                self, "Config not loaded",
                f"{path} cannot be used, so nothing was changed. Correct the file "
                f"or choose another one.\n\n{exc}",
            )
            return
        self._config_path = Path(path)
        self._cfg_label.setText(str(self._config_path))
        # The boxes override the config, so they have to show its values. A value that
        # the file leaves out stays as it is in the box.
        if "max_epochs" in config.trainer.model_fields_set:
            self._epochs_spin.setValue(config.trainer.max_epochs)
        if "num_class" in config.model.model_fields_set:
            self._num_class_spin.setValue(config.model.num_class)
        elif config.behaviour_schema.labels:
            self._set_num_classes(self._training_files)
        if "run_name" in config.model_fields_set:
            self._run_name_edit.setText(config.run_name)
        log.info(
            "Training config set to %s: %d epochs, %d classes, run name %s",
            path,
            self._epochs_spin.value(),
            self._num_class_spin.value(),
            self._run_name_edit.text(),
        )

    def _on_start_training(self) -> None:
        log.debug(
            "Start training clicked: %d training file(s), config %s",
            len(self._training_files),
            self._config_path,
        )
        if not self._training_files:
            log.warning(
                "Start training clicked with no training files; nothing launched"
            )
            QMessageBox.warning(self, "No files", "Add labelled HDF5 files first.")
            return
        if self._training_proc is not None and self._training_proc.poll() is None:
            log.warning(
                "Start training clicked while training is running; nothing launched"
            )
            QMessageBox.warning(self, "Already running", "Training is already in progress.")
            return

        _output_dir = str(resolve_output_dir("runs"))

        cmd = [
            sys.executable, "-u", "-m", "poser.cli.main", "train",
            *[str(f) for f in self._training_files],
            "--epochs", str(self._epochs_spin.value()),
            "--name", self._run_name_edit.text(),
            "--num-class", str(self._num_class_spin.value()),
            "--output", _output_dir,
        ]
        if self._config_path:
            cmd += ["--config", str(self._config_path)]
        if self._auto_lr_cb.isChecked():
            cmd += ["--auto-lr"]

        self._log_text.clear()
        self._log_signal.emit(f"$ {' '.join(cmd)}\n")

        try:
            import os
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"  # force line-by-line flush
            env["PYTHONUTF8"] = "1"        # UTF-8 stdout so Rich/unicode don't crash cp1252 pipe
            self._training_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except Exception as exc:
            log.exception("Could not launch training: %s", " ".join(cmd))
            QMessageBox.critical(self, "Launch error", str(exc))
            return

        log.info("Training launched: %s", " ".join(cmd))
        self._btn_train.setEnabled(False)
        self._btn_stop.setEnabled(True)

        # Stream stdout in background thread
        threading.Thread(target=self._stream_output, daemon=True).start()

    def _on_stop_training(self) -> None:
        log.debug(
            "Stop training clicked; training process pid %s",
            getattr(self._training_proc, "pid", None),
        )
        if self._training_proc and self._training_proc.poll() is None:
            self._training_proc.terminate()
            log.info("Training stopped by the user; terminated the training process")
            self._log_signal.emit("\n[TRAINING STOPPED BY USER]")
        self._btn_train.setEnabled(True)
        self._btn_stop.setEnabled(False)

    def _on_log(self, text: str) -> None:
        self._log_text.append(text.rstrip())

    def _on_training_done(self, exit_code: int) -> None:
        self._btn_train.setEnabled(True)
        self._btn_stop.setEnabled(False)
        if exit_code == 0:
            log.info("Training finished successfully (exit code 0)")
            self._log_signal.emit("\n✅ Training completed successfully.")
        else:
            log.warning(
                "Training exited with code %d; its output is in the Training Log",
                exit_code,
            )
            log.debug(
                "End of the Training Log:\n%s",
                "\n".join(self._log_text.toPlainText().splitlines()[-30:]),
            )
            self._log_signal.emit(f"\n❌ Training exited with code {exit_code}.")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _stream_output(self) -> None:
        """Read subprocess stdout line-by-line and emit to log."""
        proc = self._training_proc
        if proc is None or proc.stdout is None:
            log.warning("No training process output to stream")
            return
        log.debug("Streaming the output of training process %s", proc.pid)
        # Use iter(readline, '') rather than 'for line in proc.stdout:' —
        # the iterator has 8 KB read-ahead buffering which delays output;
        # readline() blocks only until the next '\n' is available.
        for line in iter(proc.stdout.readline, ""):
            self._log_signal.emit(line)
        proc.wait()
        self._done_signal.emit(proc.returncode)

    def _update_file_label(self) -> None:
        n = len(self._training_files)
        names = ", ".join(f.name for f in self._training_files[:3])
        suffix = f" … (+{n-3} more)" if n > 3 else ""
        self._file_list_label.setText(f"{n} file(s): {names}{suffix}")

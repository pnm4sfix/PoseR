"""
_panels/analysis_panel.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Analysis Panel — bout detection and manual bout definition.

Features:
* Automatic bout detection via orthogonal or egocentric variance
* Threshold slider with live preview on a matplotlib figure
* Manual bout definition: user adjusts the frame slider and clicks
  Start / End to define bout boundaries (Feature 5)
* Frame export for finetuning (Feature 3)
"""
from __future__ import annotations

import bisect
import logging
from pathlib import Path
from typing import Dict, List, Optional

import napari
import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from poser.core.bout_detection import manual_bout
from poser.core.session import SessionEntry, SessionManager
from poser.core.settings import resolve_output_dir

log = logging.getLogger(__name__)

# The defaults of the detectors in poser.core.bout_detection.
_DEFAULT_THRESHOLDS = {"orthogonal": 2.0, "egocentric": 7.0}


class AnalysisPanel(QWidget):
    """Bout detection and manual annotation widget.

    Parameters
    ----------
    viewer:
        The running ``napari.Viewer`` instance.
    session:
        Shared :class:`~poser.core.session.SessionManager`.
    """

    bouts_changed = Signal(object)  # the SessionEntry whose bouts changed

    def __init__(
        self,
        viewer: napari.Viewer,
        session: Optional[SessionManager] = None,
    ):
        super().__init__()
        self._viewer = viewer
        self._session = session or SessionManager(viewer=viewer)
        self._manual_start: Optional[int] = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        # ── Parameters ────────────────────────────────────────────────
        params_grp = QGroupBox("Bout Detection Parameters")
        params_lay = QVBoxLayout(params_grp)

        # Method selector
        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method:"))
        self._method_combo = QComboBox()
        self._method_combo.addItems(list(_DEFAULT_THRESHOLDS))
        self._method_combo.currentTextChanged.connect(self._on_method_changed)
        method_row.addWidget(self._method_combo)
        params_lay.addLayout(method_row)

        # FPS
        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel("FPS:"))
        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(1, 500)
        self._fps_spin.setValue(25)
        fps_row.addWidget(self._fps_spin)
        params_lay.addLayout(fps_row)

        # Individual
        ind_row = QHBoxLayout()
        ind_row.addWidget(QLabel("Individual:"))
        self._individual_combo = QComboBox()
        ind_row.addWidget(self._individual_combo)
        params_lay.addLayout(ind_row)

        # Center node
        center_row = QHBoxLayout()
        center_row.addWidget(QLabel("Center node index:"))
        self._center_node_spin = QSpinBox()
        self._center_node_spin.setRange(0, 999)
        self._center_node_spin.setValue(0)
        self._center_node_spin.setToolTip(
            "Index of the body-part used as the reference/centre node "
            "for egocentric and orthogonal projection calculations."
        )
        center_row.addWidget(self._center_node_spin)
        params_lay.addLayout(center_row)

        # Threshold
        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Threshold:"))
        self._thresh_spin = QDoubleSpinBox()
        self._thresh_spin.setRange(0.0, 1000.0)
        self._thresh_spin.setSingleStep(0.5)
        self._thresh_spin.setDecimals(2)
        self._thresh_spin.setToolTip(
            "How far a movement must stand out from the rest of the recording to "
            "count as a bout.\nA higher value finds fewer, stronger bouts. "
            "Each method starts at its own value."
        )
        self._on_method_changed(self._method_combo.currentText())
        thresh_row.addWidget(self._thresh_spin)
        params_lay.addLayout(thresh_row)

        # Min / max bout length
        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Min frames:"))
        self._min_frames_spin = QSpinBox()
        self._min_frames_spin.setRange(1, 10000)
        self._min_frames_spin.setValue(10)
        dur_row.addWidget(self._min_frames_spin)
        dur_row.addWidget(QLabel("Max frames:"))
        self._max_frames_spin = QSpinBox()
        self._max_frames_spin.setRange(1, 100000)
        self._max_frames_spin.setValue(300)
        dur_row.addWidget(self._max_frames_spin)
        params_lay.addLayout(dur_row)

        root.addWidget(params_grp)

        # ── Run auto detection ────────────────────────────────────────
        btn_detect = QPushButton("▶  Detect Bouts Automatically")
        btn_detect.clicked.connect(self._on_detect)
        root.addWidget(btn_detect)

        self._bout_count_label = QLabel("Bouts detected: —")
        root.addWidget(self._bout_count_label)

        # ── Manual bout definition  (Feature 5) ──────────────────────
        manual_grp = QGroupBox("Manual Bout Definition")
        manual_lay = QVBoxLayout(manual_grp)

        manual_info = QLabel(
            "Adjust the viewer frame slider, then click [Set Start] / [Set End]."
        )
        manual_info.setWordWrap(True)
        manual_info.setStyleSheet("font-size: 10px; color: grey;")
        manual_lay.addWidget(manual_info)

        # Current frame readout
        self._frame_label = QLabel("Current frame: 0")
        manual_lay.addWidget(self._frame_label)

        # Sync with viewer dims
        try:
            self._viewer.dims.events.current_step.connect(self._on_frame_changed)
        except Exception:
            log.debug(
                "Cannot follow the viewer frame slider; the frame readout stays at 0",
                exc_info=True,
            )

        btn_row = QHBoxLayout()
        self._btn_set_start = QPushButton("Set Start")
        self._btn_set_start.clicked.connect(self._on_set_start)
        self._btn_set_end = QPushButton("Set End  →  Add Bout")
        self._btn_set_end.clicked.connect(self._on_set_end)
        self._btn_set_end.setEnabled(False)
        btn_row.addWidget(self._btn_set_start)
        btn_row.addWidget(self._btn_set_end)
        manual_lay.addLayout(btn_row)

        self._manual_range_label = QLabel("Range: — to —")
        manual_lay.addWidget(self._manual_range_label)

        root.addWidget(manual_grp)

        # ── Frame export  (Feature 3) ─────────────────────────────────
        export_grp = QGroupBox("Export Frame for Finetuning")
        export_lay = QVBoxLayout(export_grp)

        export_type_row = QHBoxLayout()
        export_type_row.addWidget(QLabel("Format:"))
        self._export_type_combo = QComboBox()
        self._export_type_combo.addItems(["YOLO (pose estimation)", "Classification (behaviour)"])
        export_type_row.addWidget(self._export_type_combo)
        export_lay.addLayout(export_type_row)

        btn_export_frame = QPushButton("Save Current Frame…")
        btn_export_frame.clicked.connect(self._on_export_frame)
        export_lay.addWidget(btn_export_frame)

        root.addWidget(export_grp)
        root.addStretch()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_method_changed(self, method: str) -> None:
        self._thresh_spin.setValue(_DEFAULT_THRESHOLDS[method])

    def _on_frame_changed(self, event=None) -> None:
        try:
            frame = int(self._viewer.dims.current_step[0])
            self._frame_label.setText(f"Current frame: {frame}")
        except Exception:
            log.debug(
                "Cannot read the current frame; the frame readout is not updated",
                exc_info=True,
            )

    def _on_set_start(self) -> None:
        try:
            self._manual_start = int(self._viewer.dims.current_step[0])
        except Exception:
            log.debug(
                "Cannot read the current frame; the manual bout starts at 0",
                exc_info=True,
            )
            self._manual_start = 0
        log.debug("Manual bout start set to frame %d", self._manual_start)
        self._manual_range_label.setText(f"Range: {self._manual_start} to —")
        self._btn_set_end.setEnabled(True)

    def _on_set_end(self) -> None:
        try:
            end_frame = int(self._viewer.dims.current_step[0])
        except Exception:
            log.debug(
                "Cannot read the current frame; using the start frame as the end",
                exc_info=True,
            )
            end_frame = self._manual_start or 0
        log.debug(
            "Set End clicked: start frame %s, end frame %d",
            self._manual_start,
            end_frame,
        )

        if self._manual_start is None or end_frame <= self._manual_start:
            log.warning(
                "Manual bout not added: end frame %d is not after start frame %s",
                end_frame,
                self._manual_start,
            )
            QMessageBox.warning(
                self, "Invalid range",
                "End frame must be after start frame."
            )
            return

        # Build a manual bout using the active session entry's coords_data
        entry = self._session.active
        coords_data = entry.coords_data if entry else None
        if not coords_data:
            log.warning(
                "Manual bout not added: no pose data loaded (active entry: %s)",
                entry.pose_path if entry else None,
            )
            QMessageBox.warning(self, "No data", "Load a pose file first.")
            return

        self.show_entry(entry)
        individual = self._individual_combo.currentText()
        bout = manual_bout(
            start=self._manual_start,
            end=end_frame,
            coords_data=coords_data,
            individual_key=individual,
        )
        # The entry's own list keeps its other bouts and their labels; the
        # Annotation panel numbers bouts in list order, so keep it in start order.
        bisect.insort(entry.bouts, bout, key=lambda b: b["start"])
        log.info(
            "Added manual bout %d-%d for %s on %s; %d bouts in total",
            self._manual_start,
            end_frame,
            individual,
            entry.pose_path,
            len(entry.bouts),
        )
        self._update_bout_count()
        log.debug(
            "Emitting bouts_changed for %s (%d bouts)",
            entry.pose_path,
            len(entry.bouts),
        )
        self.bouts_changed.emit(entry)

        self._manual_range_label.setText(
            f"Added: {self._manual_start} → {end_frame}  "
            f"(total {len(entry.bouts)} bouts)"
        )
        self._manual_start = None
        self._btn_set_end.setEnabled(False)

    def _on_detect(self) -> None:
        entry = self._session.active
        if entry is None or not entry.coords_data:
            log.warning(
                "Bout detection skipped: no pose data loaded (active entry: %s)",
                entry.pose_path if entry else None,
            )
            QMessageBox.warning(self, "No data", "Load a pose file first.")
            return

        from poser.core.bout_detection import orthogonal_variance, egocentric_variance

        coords_data = entry.coords_data

        self.show_entry(entry)
        individual = self._individual_combo.currentText()
        ind = coords_data[individual]
        x = np.array(ind["x"]).astype(float)   # (n_nodes, n_frames)
        y = np.array(ind["y"]).astype(float)
        n_nodes, n_frames = x.shape

        # Build flat (n_nodes * n_frames, 3) array with columns (frame, y, x)
        # matching what the bout detection functions expect after reshape(n_nodes, -1, 3)
        frame_idx = np.tile(np.arange(n_frames, dtype=float), n_nodes)
        points = np.column_stack([frame_idx, y.flatten(), x.flatten()])
        np.nan_to_num(points, copy=False)

        fps = self._fps_spin.value()
        method = self._method_combo.currentText()
        center_node = min(self._center_node_spin.value(), n_nodes - 1)
        threshold = self._thresh_spin.value()
        log.debug(
            "Detecting bouts on %s: individual %s, %d nodes x %d frames "
            "(%d NaN coordinates set to 0), method %s, fps %d, centre node %d, "
            "threshold %.2f",
            entry.pose_path,
            individual,
            n_nodes,
            n_frames,
            int(np.isnan(x).sum() + np.isnan(y).sum()),
            method,
            fps,
            center_node,
            threshold,
        )

        try:
            if method == "egocentric":
                bouts, *_ = egocentric_variance(
                    points,
                    center_node=center_node,
                    fps=fps,
                    n_nodes=n_nodes,
                    amd_threshold=threshold,
                )
            else:
                bouts, *_ = orthogonal_variance(
                    points,
                    center_node=center_node,
                    fps=fps,
                    n_nodes=n_nodes,
                    amd_threshold=threshold,
                )
        except Exception as exc:
            log.exception(
                "Bout detection with the %s method failed on %s",
                method,
                entry.pose_path,
            )
            QMessageBox.critical(self, "Detection error", str(exc))
            return

        # Detection functions return (start, end) tuples — convert to dicts
        bouts = [
            {"start": int(start), "end": int(end), "individual": individual}
            for start, end in bouts
        ]
        log.debug(
            "The %s method found %d bouts before the length filter", method, len(bouts)
        )

        # Filter by duration
        min_f = self._min_frames_spin.value()
        max_f = self._max_frames_spin.value()
        bouts = [b for b in bouts if min_f <= (b["end"] - b["start"]) <= max_f]
        log.info(
            "Detected %d bouts on %s (individual %s, method %s, fps %d, "
            "centre node %d, %d-%d frames long)",
            len(bouts),
            entry.pose_path,
            individual,
            method,
            fps,
            center_node,
            min_f,
            max_f,
        )

        kept = self._save_bouts_to_session(bouts, individual)
        self._update_bout_count(kept)
        log.debug(
            "Emitting bouts_changed for %s (%d bouts)",
            entry.pose_path,
            len(entry.bouts),
        )
        self.bouts_changed.emit(entry)

    def _save_bouts_to_session(self, bouts: list, individual: str) -> int:
        """Store the bouts detected on individual, keeping its labelled bouts."""
        entry = self._session.active
        if entry is None:
            return 0
        others = [
            b
            for b in entry.bouts
            if entry.individual_of(b) != individual
            # New poses can lack an animal; of its bouts only the labelled ones stay.
            and (entry.individual_of(b) in entry.coords_data or b.get("label", -1) >= 0)
        ]
        own = [b for b in entry.bouts if entry.individual_of(b) == individual]
        # Labelled bouts stay as they are, so a detected bout that shares a frame
        # with one (end frames are exclusive) is dropped.
        kept = [b for b in own if b.get("label", -1) >= 0]
        added = [
            b
            for b in bouts
            if not any(b["start"] < k["end"] and k["start"] < b["end"] for k in kept)
        ]
        entry.bouts = sorted(others + kept + added, key=lambda b: b["start"])
        log.debug(
            "Stored %d bouts on session entry %s: kept its %d labelled bouts, "
            "replaced its %d unlabelled bouts, added %d detected bouts and dropped "
            "%d that overlap a labelled bout; left the %d bouts of other individuals "
            "than %s",
            len(entry.bouts),
            entry.pose_path,
            len(kept),
            len(own) - len(kept),
            len(added),
            len(bouts) - len(added),
            len(others),
            individual,
        )
        return len(kept)

    def _on_export_frame(self) -> None:
        try:
            frame_idx = int(self._viewer.dims.current_step[0])
        except Exception:
            log.debug("Cannot read the current frame; exporting frame 0", exc_info=True)
            frame_idx = 0

        entry = self._session.active
        self.show_entry(entry)
        export_type = self._export_type_combo.currentText()
        individual = self._individual_combo.currentText()
        log.debug(
            "Export frame %d of %s as %s, individual %s",
            frame_idx,
            entry.pose_path if entry else None,
            export_type,
            individual,
        )

        if "YOLO" in export_type:
            output_dir = QFileDialog.getExistingDirectory(
                self, "Select output directory", str(resolve_output_dir("frames"))
            )
            if not output_dir:
                log.debug("YOLO frame export cancelled in the folder dialog")
                return
            log.debug("YOLO frame export folder chosen: %s", output_dir)

            # Need a frame image — try to get from viewer
            frame_image = self._get_frame_image(frame_idx)
            if frame_image is None:
                log.warning(
                    "YOLO frame export skipped: no image for frame %d in the viewer",
                    frame_idx,
                )
                QMessageBox.warning(self, "No image", "No image layer found in viewer.")
                return

            try:
                keypoints = self._find_keypoints(frame_idx, individual, entry)
            except ValueError as exc:
                log.warning("YOLO frame export skipped: %s", exc)
                QMessageBox.warning(self, "Two points for one body point", str(exc))
                return
            if keypoints is None:
                log.warning(
                    "YOLO frame export skipped: no keypoints for %s at frame %d",
                    individual,
                    frame_idx,
                )
                QMessageBox.warning(
                    self, "No keypoints",
                    f"No pose data found for individual '{individual}' "
                    f"at frame {frame_idx}.\n\n"
                    "Make sure a pose file is loaded and the correct "
                    "individual is selected."
                )
                return

            empty = np.isnan(keypoints[:, :2]).all()
            found = []
            for name in entry.coords_data if empty else ():
                other = self._find_keypoints(frame_idx, name, entry)
                # None: the pose data of that animal ends before this frame.
                if other is not None and not np.isnan(other[:, :2]).all():
                    found.append(name)
            if found:
                # Saved without a label, the other animal would count as background.
                log.warning(
                    "YOLO frame export skipped: %s is not in frame %d, but %s",
                    individual,
                    frame_idx,
                    found,
                )
                QMessageBox.warning(
                    self, "Animal not found",
                    f"{individual} was not found in frame {frame_idx}, but "
                    f"{', '.join(found)} was.\n\nChoose another animal in the "
                    "Individual box, or go to another frame."
                )
                return

            from poser.core.frame_export import save_frame_as_yolo
            img_path, label_path = save_frame_as_yolo(
                frame_image=frame_image,
                keypoints=keypoints,
                frame_idx=frame_idx,
                source_stem=entry.stem if entry else "frame",
                output_dir=Path(output_dir),
            )
            log.info(
                "Saved frame %d with %d keypoints for YOLO: image %s, label %s",
                frame_idx,
                len(keypoints),
                img_path,
                label_path,
            )
            message = f"Image: {img_path}\nLabel: {label_path}"
            if empty:
                message = f"Saved as an example without an animal.\n{message}"
            QMessageBox.information(self, "Saved", message)

        else:  # Classification
            # Frames are appended, so an existing file is no reason to warn.
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Add the frame to",
                str(resolve_output_dir("frames") / "classification_frames.h5"),
                "HDF5 (*.h5)",
                options=QFileDialog.DontConfirmOverwrite,
            )
            if not path:
                log.debug("Classification frame export cancelled in the save dialog")
                return
            log.debug("Classification frame file chosen: %s", path)

            if entry is None or not entry.coords_data:
                log.warning(
                    "Classification frame export skipped: no pose data loaded "
                    "(active entry: %s)",
                    entry.pose_path if entry else None,
                )
                QMessageBox.warning(self, "No data", "No pose data loaded.")
                return

            label, ok = self._ask_label()
            if not ok:
                log.debug("Classification frame export cancelled in the label dialog")
                return

            from poser.core.frame_export import save_frame_as_classification
            h5_path = save_frame_as_classification(
                coords_data=entry.coords_data,
                individual_key=individual,
                frame_idx=frame_idx,
                label=label,
                source_file=entry.pose_path,
                output_dir=Path(path).parent,
                file_name=Path(path).name,
            )
            log.info(
                "Added frame %d of %s (individual %s, label %s) to %s",
                frame_idx,
                entry.pose_path,
                individual,
                label,
                h5_path,
            )
            QMessageBox.information(self, "Saved", f"Saved classification frame to:\n{h5_path}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_bout_count(self, kept: int = 0) -> None:
        entry = self._session.active
        count = len(entry.bouts) if entry is not None else 0
        suffix = f" ({kept} labelled kept)" if kept else ""
        self._bout_count_label.setText(f"Bouts detected: {count}{suffix}")

    def _get_frame_image(self, frame_idx: int):
        """Try to extract a 2-D image array from the *visible* active image layer."""
        import napari.layers
        # Prefer the visible layer; if none visible, take the first image layer
        candidates = [
            lyr for lyr in self._viewer.layers
            if isinstance(lyr, napari.layers.Image)
        ]
        visible = [lyr for lyr in candidates if lyr.visible]
        layer = visible[0] if visible else (candidates[0] if candidates else None)
        if layer is None:
            log.debug("No Image layer in the viewer to read frame %d from", frame_idx)
            return None
        try:
            data = layer.data
            if hasattr(data, 'compute'):   # dask array
                frame = data[frame_idx].compute()
            else:
                frame = np.array(data[frame_idx])
            return frame
        except Exception:
            log.debug(
                "Cannot read frame %d from image layer %s; no image to export",
                frame_idx,
                layer.name,
                exc_info=True,
            )
            return None

    def _find_keypoints(
        self, frame_idx: int, individual: str, entry: SessionEntry | None
    ) -> Optional[np.ndarray]:
        """Read keypoints from the Points layer, or from the pose data without one."""
        # The layer comes first: it holds points corrected by hand.
        keypoints = self._get_keypoints_from_layer(frame_idx, individual, entry)
        if keypoints is None:
            log.debug("No keypoints on a visible Points layer; trying the pose data")
            keypoints = self._get_keypoints(frame_idx, individual, entry)
        return keypoints

    def _get_keypoints_from_layer(
        self, frame_idx: int, individual: str, entry: SessionEntry | None
    ) -> Optional[np.ndarray]:
        """Read (V, 3) keypoints for frame_idx from the entry's visible Points layer.

        Returns:
            Columns x, y, confidence, with NaN for a body point that has no point in
            the layer. Without pose data, the points in the order they were added.
            None if the entry has no such layer or no such frame.

        Raises:
            ValueError: If a body point has two points in the frame.
        """
        import napari.layers
        poses = entry.coords_data if entry is not None else {}
        layers = [
            lyr for lyr in self._viewer.layers if isinstance(lyr, napari.layers.Points)
        ]
        if entry is not None:
            taken = {name for e in self._session.entries for name in e.layer_names}
            layers = [lyr for lyr in layers if lyr.name in entry.layer_names] or [
                # Renamed in napari, or drawn by hand on a video without pose data.
                lyr
                for lyr in layers
                if lyr.name not in taken and ("node" in lyr.properties or not poses)
            ]
        visible_pts = [lyr for lyr in layers if lyr.visible]
        if not visible_pts:
            log.debug("No visible Points layer to read keypoints from")
            return None
        layer = visible_pts[0]
        pts = layer.data          # (N, 3): frame, y, x
        props = layer.properties

        n_nodes, n_frames = poses[individual]["x"].shape if poses else (0, 0)
        frame_mask = pts[:, 0].astype(int) == frame_idx
        if not frame_mask.any() and frame_idx >= n_frames:
            log.debug(
                "Points layer %s ends before frame %d", layer.name, frame_idx
            )
            return None

        xs = pts[frame_mask, 2]
        ys = pts[frame_mask, 1]
        confs = props.get("confidence", np.ones(len(pts)))[frame_mask]
        inds  = props.get("ind",        np.zeros(len(pts), dtype=int))[frame_mask]
        if not poses:
            return np.stack([xs, ys, confs], axis=-1)[inds == inds.min()]

        # The layer leaves out missing points, so node says which ones are there.
        nodes = props["node"][frame_mask]
        for place, name in enumerate(poses):
            own, counts = np.unique(nodes[inds == place], return_counts=True)
            # napari numbers every point added by hand like the last one in the layer.
            if len(own) == 1 and counts[0] == n_nodes:
                nodes[inds == place] = np.arange(n_nodes)  # all added, in their order
            elif (counts > 1).any():
                raise ValueError(
                    f"Body point {own[counts > 1][0]} of {name} has two points in "
                    f"frame {frame_idx}, so nothing was saved. Delete the point that "
                    "you added. A missing body point is saved as not visible, and a "
                    "wrong one can be moved."
                )

        # map individual name to index
        ind_names = sorted(set(inds))
        try:
            ind_idx = int(individual.replace("ind", "")) - 1
        except Exception:
            log.debug(
                "No individual number in %s; using individual 0 of the Points layer",
                individual,
                exc_info=True,
            )
            ind_idx = 0

        ind_mask = inds == ind_idx
        if not ind_mask.any():
            # fallback: just use all points at this frame
            log.debug(
                "No points of individual %d at frame %d; using all %d points",
                ind_idx,
                frame_idx,
                len(xs),
            )
            ind_mask = np.ones(len(xs), dtype=bool)

        keypoints = np.full((n_nodes, 3), np.nan)
        keypoints[nodes[ind_mask]] = np.stack([xs, ys, confs], axis=-1)[ind_mask]
        return keypoints

    def _get_keypoints(self, frame_idx: int, individual: str, entry) -> Optional[np.ndarray]:
        """Return (V, 3) keypoints for frame_idx from session coords_data.

        Columns are x, y, confidence, with NaN for a missing body point. Pose data
        without confidence gives (V, 2).
        """
        if entry is None or not entry.coords_data:
            log.debug("No session pose data to read keypoints from")
            return None
        ind = entry.coords_data.get(individual)
        if ind is None:
            log.debug(
                "Individual %s is not in the pose data of %s (%s)",
                individual,
                entry.pose_path,
                list(entry.coords_data),
            )
            return None
        import pandas as pd
        x = ind["x"]
        y = ind["y"]
        ci = ind.get("ci")
        if isinstance(x, np.ndarray):
            x = pd.DataFrame(x)
            y = pd.DataFrame(y)
            if ci is not None:
                ci = pd.DataFrame(ci)
        n_nodes, n_frames = x.shape
        if frame_idx >= n_frames:
            log.debug(
                "Frame %d is past the end of the pose data (%d frames)",
                frame_idx,
                n_frames,
            )
            return None
        xs = x.iloc[:, frame_idx].to_numpy(dtype=float)  # (V,)
        ys = y.iloc[:, frame_idx].to_numpy(dtype=float)  # (V,)
        if ci is not None:
            cs = ci.iloc[:, frame_idx].to_numpy(dtype=float)
            keypoints = np.stack([xs, ys, cs], axis=-1)  # (V, 3)
        else:
            keypoints = np.stack([xs, ys], axis=-1)  # (V, 2)
        keypoints[~keypoints.any(axis=1)] = np.nan  # some files store missing as 0
        return keypoints

    def _ask_label(self):
        """Simple input dialog to ask for a behaviour label index."""
        from qtpy.QtWidgets import QInputDialog
        val, ok = QInputDialog.getInt(self, "Label", "Behaviour label index:", 0, 0, 999)
        return val, ok

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def show_entry(self, entry: SessionEntry | None) -> None:
        """List the animals of entry in the Individual box, keeping the one chosen."""
        individuals = list(entry.coords_data) if entry is not None else []
        log.debug("Individuals set to %s", individuals)
        chosen = self._individual_combo.currentText()
        self._individual_combo.clear()
        self._individual_combo.addItems(individuals)
        # Without that name in the list, the first animal stays selected.
        self._individual_combo.setCurrentText(chosen)

    @property
    def bouts(self) -> List[dict]:
        """A copy of the active entry's bouts; empty when no entry is active."""
        entry = self._session.active
        return list(entry.bouts) if entry is not None else []

"""
api.py
~~~~~~
High-level :class:`PoseR` facade for notebook / script use.

This is the primary Python API for interacting with PoseR programmatically,
without the napari GUI or CLI.

Example
-------
::

    from poser import PoseR

    p = PoseR(config="decoder_config.yml")

    # Load and analyse a single pose file
    coords = p.load("my_recording.h5")
    bouts  = p.detect_bouts(coords)
    labels = p.predict("my_recording.h5", checkpoint="model.ckpt")

    # Batch
    results = p.batch(pose_files=["a.h5", "b.h5"], checkpoint="model.ckpt")

    # Train (fully external — launches CLI subprocess)
    p.train(files=["labelled.h5"], epochs=100)
"""
from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np

log = logging.getLogger(__name__)


class PoseR:
    """Programmatic entry-point for PoseR.

    Parameters
    ----------
    config:
        Path to a ``decoder_config.yml`` or a
        :class:`~poser.training.config.TrainingConfig` instance.
        If ``None``, a default configuration is used.
    device:
        Device of :meth:`predict` and :meth:`batch` — ``"cpu"``, ``"cuda"``,
        ``"mps"``, or ``"auto"``.  One that this computer lacks is a ``ValueError``.
    """

    def __init__(
        self,
        config: Optional[Union[str, Path, "TrainingConfig"]] = None,
        device: str = "auto",
    ):
        from poser.core.settings import resolve_device  # lazy: imports torch
        from poser.training.config import TrainingConfig

        if config is None:
            self._config = TrainingConfig()
        elif isinstance(config, TrainingConfig):
            self._config = config
        else:
            self._config = TrainingConfig.from_yaml(config)

        if device != "auto":
            resolve_device(device)  # stops here if there is no such device
        self._device = device

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> "TrainingConfig":
        return self._config

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def load(
        self,
        pose_file: str | Path,
        *,
        confidence_threshold: Optional[float] = None,
        bodypoints: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Load a pose file and return a ``coords_data`` dict.

        Supports DLC HDF5, SLEAP HDF5, and PoseR native HDF5.

        Parameters
        ----------
        confidence_threshold:
            ``x`` and ``y`` of points with a lower confidence become NaN.
            Overrides ``config.data.confidence_threshold``.

        Returns
        -------
        coords_data : dict
            ``{individual_key: {"x": ndarray, "y": ndarray, "ci": ndarray}}``
        """
        from poser.core.io import read_coords

        if confidence_threshold is None:
            confidence_threshold = self._config.data.confidence_threshold
        return read_coords(
            pose_file,
            confidence_threshold=confidence_threshold,
            bodypoints=bodypoints,
        )

    # ------------------------------------------------------------------
    # Bout detection
    # ------------------------------------------------------------------

    def detect_bouts(
        self,
        coords_data: Dict[str, Any],
        *,
        individual: Optional[str] = None,
        method: str = "orthogonal",
        fps: Optional[int] = None,
        center_node: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Detect locomotion bouts from *coords_data*.

        Parameters
        ----------
        coords_data:
            Output of :meth:`load` or ``read_coords``.
        individual:
            Name of the animal, a key of *coords_data*.  ``None`` takes the first.
        method:
            ``"orthogonal"`` (default) or ``"egocentric"``.
        fps:
            Overrides ``config.data.fps``.
        center_node:
            Overrides ``config.data.center_node``.

        Returns
        -------
        bouts : list of dicts
            Each dict has keys ``start`` and ``end``, in frames.
        """
        from poser.core.bout_detection import orthogonal_variance, egocentric_variance

        fps = fps or self._config.data.fps
        if center_node is None:
            center_node = self._config.data.center_node

        pose = coords_data[_choose_individual(coords_data, individual)]
        rows = _frame_y_x(pose)
        points = rows.reshape(-1, 3)
        threshold = self._config.data.confidence_threshold
        ci = np.nan_to_num(np.array(pose["ci"], dtype=float)) if threshold else None

        if method == "egocentric":
            bouts, *_ = egocentric_variance(
                points, center_node=center_node, fps=fps,
                n_nodes=len(rows), confidence_threshold=threshold, ci=ci,
            )
        else:
            bouts, *_ = orthogonal_variance(
                points, center_node=center_node, fps=fps,
                n_nodes=len(rows), confidence_threshold=threshold, ci=ci,
            )

        return [{"start": start, "end": end} for start, end in bouts]

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess(
        self,
        coords_data: Dict[str, Any],
        bouts: List[Dict[str, Any]],
        *,
        individual: Optional[str] = None,
    ) -> np.ndarray:
        """Preprocess *bouts*, from :meth:`detect_bouts`, into model-ready tensor.

        *individual* is the animal's name.  ``None`` takes the first.

        Returns
        -------
        X : np.ndarray, shape ``(N, C, T2, V, M)``
        """
        from poser.core.preprocessing import preprocess_bouts

        dcfg = self._config.data
        pose = coords_data[_choose_individual(coords_data, individual)]
        egocentric = _frame_y_x(pose)
        if "center" in dcfg.steps:
            egocentric[..., 1:] -= egocentric[[dcfg.center_node], :, 1:]

        padded, _ = preprocess_bouts(
            egocentric=egocentric,
            ci=np.nan_to_num(np.array(pose["ci"], dtype=float)),
            bouts=[(bout["start"], bout["end"]) for bout in bouts],
            C=dcfg.C,
            T=dcfg.T,
            T2=dcfg.T2,
            fps=dcfg.fps,
            denominator=dcfg.denominator,
            T_method=dcfg.T_method,
            head_node=dcfg.head_node,
            align_data="align" in dcfg.steps,
        )
        return padded

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        pose_file: Optional[str | Path] = None,
        *,
        coords_data: Optional[Dict[str, Any]] = None,
        checkpoint: str | Path,
        individual: Optional[str] = None,
    ) -> Dict[int, int]:
        """Label every frame, as the Inference panel does.

        Either *pose_file* or *coords_data* must be provided.  The decoder's own
        settings are used, not those of :attr:`config`.  *individual* is the
        animal's name; ``None`` takes the first.

        Returns
        -------
        predictions : dict
            ``{frame_index: predicted_label}``
        """
        from poser.core.inference import Inference  # lazy: imports torch
        from poser.core.settings import resolve_device, settings  # lazy: imports torch

        if coords_data is None and pose_file is None:
            raise ValueError("Provide either pose_file or coords_data.")

        inference = Inference()
        inference.model_load(checkpoint, resolve_device(self._device))
        inference.input_load(pose_file if coords_data is None else None, coords_data)
        individual = _choose_individual(inference.individuals, individual)
        inference.individual_select(individual)
        inference.input_adapt()
        log.info("Decoding %d frames of %s", inference.n_frames, individual)
        batches = inference.iter_predictions(settings.inference_batch_size)
        return dict(enumerate(np.concatenate(list(batches)).tolist()))

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def batch(
        self,
        pose_files: List[str | Path],
        *,
        checkpoint: Optional[str | Path] = None,
        mode: str = "behaviour",
        output_dir: str | Path | None = None,
        n_individuals: int = 1,
    ) -> List[Any]:
        """Batch-process multiple pose files.

        Returns
        -------
        results : list of BatchResult
        """
        from poser.core.batch import BatchJob
        from poser.core.settings import resolve_output_dir

        job = BatchJob(
            pose_files=[Path(f) for f in pose_files],
            mode=mode,
            checkpoint=Path(checkpoint) if checkpoint else None,
            config=self._config,
            output_dir=Path(output_dir) if output_dir else resolve_output_dir("batch"),
            n_individuals=n_individuals,
            device=self._device,
        )
        return job.run()

    # ------------------------------------------------------------------
    # Training (external subprocess)
    # ------------------------------------------------------------------

    def train(
        self,
        files: List[str | Path],
        *,
        config_path: Optional[str | Path] = None,
        epochs: Optional[int] = None,
        run_name: Optional[str] = None,
        blocking: bool = True,
    ) -> Optional[subprocess.Popen]:
        """Launch training as a ``poser train`` CLI subprocess.

        This keeps the napari GUI (or calling notebook) responsive.

        Parameters
        ----------
        files:
            Labelled HDF5 classification files.
        config_path:
            YAML config to pass to the CLI.  If ``None``, saves the current
            :attr:`config` and its skeleton to a temp folder.
        epochs:
            Override ``trainer.max_epochs``.
        run_name:
            Override ``run_name``.
        blocking:
            If ``True`` (default), wait for the subprocess to finish.

        Returns
        -------
        proc : subprocess.Popen or None
            ``None`` when ``blocking=True`` (training has finished).
        """
        import tempfile

        import yaml

        from poser.skeletons.registry import get_skeleton, list_skeletons

        cfg_path = config_path
        if cfg_path is None:
            folder = Path(tempfile.mkdtemp())
            cfg_path = self._config.to_yaml(folder / "decoder_config.yml")
            layout = self._config.model.layout
            if layout in list_skeletons():
                # The new process finds a skeleton of the project next to the config.
                skeleton = get_skeleton(layout).to_dict()
                (folder / "skeleton.yaml").write_text(yaml.safe_dump(skeleton))

        cmd = [
            sys.executable, "-m", "poser.cli.main",
            "train",
            "--config", str(cfg_path),
            *[str(f) for f in files],
        ]
        if epochs:
            cmd += ["--epochs", str(epochs)]
        if run_name:
            cmd += ["--name", run_name]

        log.info("Launching training subprocess: %s", cmd)
        proc = subprocess.Popen(cmd)

        if blocking:
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(f"Training failed with exit code {proc.returncode}.")
            return None

        return proc

    # ------------------------------------------------------------------
    # Skeleton helpers
    # ------------------------------------------------------------------

    def list_skeletons(self) -> List[str]:
        """Return all registered skeleton names."""
        from poser.skeletons.registry import list_skeletons
        return list_skeletons()

    def get_skeleton(self, name: str):
        """Return a :class:`~poser.skeletons.base.BaseSkeletonSpec` by name."""
        from poser.skeletons.registry import get_skeleton
        return get_skeleton(name)

    def __repr__(self) -> str:
        return (
            f"PoseR(layout={self._config.model.layout!r}, "
            f"num_class={self._config.model.num_class}, "
            f"device={self._device!r})"
        )


def _choose_individual(names: Iterable[str], wanted: Optional[str]) -> str:
    """Return wanted, or the first of names if it is None."""
    names = list(names)
    if wanted is None:
        return names[0]
    if wanted not in names:
        raise ValueError(
            f"There is no individual {wanted!r}. Choose one of: {', '.join(names)}."
        )
    return wanted


def _frame_y_x(pose: Dict[str, Any]) -> np.ndarray:
    """Return each body point's frame number, y and x, (V, T, 3), with 0 for NaN."""
    x, y = (np.array(pose[key], dtype=float) for key in ("x", "y"))
    frames = np.broadcast_to(np.arange(x.shape[1]), x.shape)
    return np.nan_to_num(np.stack([frames, y, x], axis=-1))

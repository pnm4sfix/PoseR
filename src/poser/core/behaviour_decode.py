"""Detect bouts in a pose file and classify them with a trained model."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from .bout_detection import orthogonal_variance
from .exceptions import CheckpointError
from .io import read_coords
from .preprocessing import fill_missing
from .schemas.training import DataConfig, TrainingConfig
from .scoring import class_names_from_checkpoint
from .settings import resolve_device, settings

log = logging.getLogger(__name__)


def decode_behaviours(
    pose_path: str,
    checkpoint: str = "",
    config: Optional[TrainingConfig] = None,
    output_dir: str = "",
    device: str = "auto",
) -> str:
    """Classify the bouts of every animal in one pose file and save them as a table.

    Args:
        pose_path: Pose file to read, in any format core.io recognises.
        checkpoint: Trained classifier checkpoint. Required.
        config: Supplies the frame rate. The rest comes from the checkpoint,
            and from config only what the checkpoint does not store.
        output_dir: Where to write the table. Empty writes beside pose_path.
        device: Where to run, as core.settings.resolve_device takes it.

    Returns:
        Path to the written <stem>_bouts.csv, or an empty string when no bouts
        were detected. It has one row per bout, with columns animal, start, end
        (one past the last frame) and label, and behaviour, the label's name, if
        the checkpoint stores names.

    Raises:
        CheckpointError: If checkpoint is empty.
        ValueError: If no animal has the body points the decoder was trained on.
    """
    # circular: inference imports poser.models, which imports _loader, which
    # imports core.augmentation, so it cannot be reached at import time
    from .inference import Inference

    data_cfg = config.data if config else DataConfig()

    coords_data = read_coords(
        pose_path, confidence_threshold=data_cfg.confidence_threshold
    )
    if not checkpoint:
        raise CheckpointError(
            "Decoding behaviour needs a trained decoder checkpoint. "
            "Pass one as BatchJob(checkpoint=...)."
        )
    inference = Inference()
    decoder = inference.model_load(Path(checkpoint), resolve_device(device), data_cfg)
    inference.input_load(coords_data=coords_data)

    fps = data_cfg.fps if "fps" in data_cfg.model_fields_set else decoder["fps"]
    if fps is None:
        fps = data_cfg.fps
        log.warning(
            "Assuming %d frames per second to find the bouts in %s, because neither "
            "a config nor %s says how fast it was filmed. Set fps in a config if "
            "that is wrong.",
            fps,
            Path(pose_path).name,
            Path(checkpoint).name,
        )

    tables, misfits = [], []
    for individual, coords in coords_data.items():
        # np.array handles both shapes core.io returns: DataFrames from read_dlc,
        # ndarrays from read_sleap and read_poser_coords.
        x, y, ci_arr = (np.array(coords[key]) for key in ("x", "y", "ci"))

        n_nodes = x.shape[0] if x.ndim >= 1 else 9
        n_frames = x.shape[1] if x.ndim == 2 else x.shape[0]

        inference.individual_select(individual)
        try:
            inference.input_adapt()
        except ValueError as exc:
            # DeepLabCut writes body points of no animal as one more individual.
            misfits.append(exc)
            log.warning("%s: %s is left out. %s", Path(pose_path).name, individual, exc)
            continue
        points = _points_from_coords(x, y, n_nodes, n_frames)
        bouts, *_ = orthogonal_variance(
            points,
            center_node=decoder["center_node"],
            fps=fps,
            n_nodes=n_nodes,
            # TrainingConfig has no amd_threshold field, so this stays the
            # orthogonal_variance default rather than becoming configurable.
            amd_threshold=2.0,
            confidence_threshold=data_cfg.confidence_threshold,
            ci=fill_missing(ci_arr) if data_cfg.confidence_threshold else None,
        )
        if not bouts:
            log.info("%s: no bouts of %s", Path(pose_path).name, individual)
            continue

        # Decoders are trained on clips cut around the middle of a bout.
        middles = [(start + end) // 2 for start, end in bouts]
        batches = inference.iter_predictions(settings.inference_batch_size, middles)
        table = pd.DataFrame(bouts, columns=["start", "end"])
        table.insert(0, "animal", individual)
        table["label"] = np.concatenate(list(batches))
        tables.append(table)
        log.info("%s: %d bouts of %s", Path(pose_path).name, len(bouts), individual)
    if len(misfits) == len(coords_data):
        raise misfits[0]
    if not tables:
        return ""

    table = pd.concat(tables)
    classes = class_names_from_checkpoint(
        torch.load(checkpoint, map_location="cpu", weights_only=False)
    )
    if classes is not None:
        table["behaviour"] = table["label"].map(classes.names)

    pose_file = Path(pose_path)
    out_dir = Path(output_dir) if output_dir else pose_file.parent
    out_path = out_dir / f"{pose_file.stem}_bouts.csv"
    table.to_csv(out_path, index=False)
    return str(out_path)


def _points_from_coords(
    x: np.ndarray, y: np.ndarray, n_nodes: int, n_frames: int
) -> np.ndarray:
    """Build the (n_nodes * n_frames, 3) frame/y/x array bout detection wants.

    Rows are node-major: every frame of node 0, then every frame of node 1.
    np.tile lays the frame column out that way and orthogonal_variance relies
    on it when it does points.reshape(n_nodes, -1, 3), so x and y must be
    flattened in the same order. Transposing first interleaves the nodes and
    silently detaches every coordinate from its frame label.
    """
    frame_idx = np.tile(np.arange(n_frames), n_nodes)
    return np.stack(
        [frame_idx, y.reshape(-1), x.reshape(-1)], axis=1
    ).astype(float)

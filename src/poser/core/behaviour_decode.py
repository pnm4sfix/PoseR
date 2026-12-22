"""Detect bouts in a pose file and classify them with a trained model."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .bout_detection import orthogonal_variance
from .exceptions import CheckpointError
from .io import read_coords
from .preprocessing import fill_missing
from .schemas.training import DataConfig, TrainingConfig
from .settings import resolve_device, settings

log = logging.getLogger(__name__)


def decode_behaviours(
    pose_path: str,
    checkpoint: str = "",
    config: Optional[TrainingConfig] = None,
    output_dir: str = "",
    device: str = "auto",
) -> str:
    """Classify the bouts in one pose file and save the predictions.

    Args:
        pose_path: Pose file to read, in any format core.io recognises.
        checkpoint: Trained classifier checkpoint. Required.
        config: Supplies the frame rate. The rest comes from the checkpoint,
            and from config only what the checkpoint does not store.
        output_dir: Where to write the .npy. Empty writes beside pose_path.
        device: Where to run, as core.settings.resolve_device takes it.

    Returns:
        Path to the written predictions, or an empty string when no bouts
        were detected.

    Raises:
        CheckpointError: If checkpoint is empty.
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
    inference.input_adapt()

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

    x, y, ci_arr = _first_individual(coords_data)

    n_nodes = x.shape[0] if x.ndim >= 1 else 9
    n_frames = x.shape[1] if x.ndim == 2 else x.shape[0]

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
        ci=ci_arr if data_cfg.confidence_threshold else None,
    )
    if not bouts:
        return ""

    # Decoders are trained on clips cut around the middle of a bout.
    middles = [(start + end) // 2 for start, end in bouts]
    batches = inference.iter_predictions(settings.inference_batch_size, middles)
    predictions = np.concatenate(list(batches))

    pose_file = Path(pose_path)
    out_dir = Path(output_dir) if output_dir else pose_file.parent
    out_path = out_dir / f"{pose_file.stem}_predictions.npy"
    np.save(out_path, predictions)
    return str(out_path)


def _first_individual(coords_data: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x, y and ci for the first individual, with missing points as 0.

    np.array handles both shapes core.io returns: DataFrames from read_dlc,
    ndarrays from read_sleap and read_poser_coords.
    """
    data = coords_data[next(iter(coords_data))]
    return (
        fill_missing(np.array(data["x"])),
        fill_missing(np.array(data["y"])),
        fill_missing(np.array(data["ci"])),
    )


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

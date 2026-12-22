"""
training/data_prep.py
~~~~~~~~~~~~~~~~~~~~~
High-level helper that turns a collection of labelled pose files into a
:class:`~torch.utils.data.DataLoader` pair (train / val) ready to pass to
:class:`~poser.training.trainer.PoseRTrainer`.

This replaces the scattered ``prepare_data`` / ``preprocess_bouts`` calls
spread across ``_widget.py``.

Usage
-----
::

    from poser.training import TrainingConfig
    from poser.training.data_prep import prepare_dataset

    cfg = TrainingConfig.from_yaml("decoder_config.yml")
    train_dl, val_dl = prepare_dataset(classification_h5_files, cfg)
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, random_split

from poser.core.frame_export import load_classification_frames
from poser.core.io import read_classification_h5
from poser.core.preprocessing import classification_data_to_bouts, mirror_y
from poser.core.dataset import PoseDataset
from poser.training.config import BehaviourSchema, TrainingConfig

log = logging.getLogger(__name__)


def _match_behaviours_by_name(
    recordings: list[tuple[Path, BehaviourSchema | None]],
    datasets: list[PoseDataset],
    config: TrainingConfig,
) -> None:
    """Relabel the datasets so that a behaviour has one number in all recordings.

    The numbers in config.behaviour_schema win. If it lists none, it gets those of
    the recordings.

    Raises:
        ValueError: If a frame has a behaviour that the config does not list.
    """
    schemas = [schema for _, schema in recordings if schema is not None]
    if schemas and not config.behaviour_schema.labels:
        config.behaviour_schema = BehaviourSchema.merge(schemas)
    labels = config.behaviour_schema.labels
    if not labels:
        return
    log.info("Behaviours: %s", labels)

    index_of = {name: idx for idx, name in labels.items()}
    index_of.update(dict.fromkeys(config.data.labels_to_ignore, -1))  # as unlabelled
    for (path, schema), ds in zip(recordings, datasets):
        if schema is None:
            log.warning(
                "%s has no names for its behaviours (*_schema.json), so its label "
                "numbers are taken to mean %s.",
                path.name,
                labels,
            )
            for idx, name in labels.items():
                if name in config.data.labels_to_ignore:
                    ds.labels[ds.labels == idx] = -1
            continue
        saved = ds.labels.copy()
        used = {
            idx: schema.labels.get(idx, str(idx))
            for idx in np.unique(saved).tolist()
            if idx >= 0  # -1 is unlabelled
        }
        unknown = sorted(set(used.values()) - set(index_of))
        if unknown:
            raise ValueError(
                f"{path.name} has behaviours {unknown} that are not in "
                f"config.behaviour_schema.labels ({sorted(index_of)}). Write the names "
                "of your behaviours there, or leave behaviour_schema (in older configs "
                "classification_dict) out of the config to use the names saved with "
                "the recordings."
            )
        for idx, name in used.items():
            ds.labels[saved == idx] = index_of[name]


def _still_clips(
    path: Path, n_frames: int, confidence_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Read a classification_frames.h5 as (N, C, n_frames, V, M) clips and labels."""
    poses, labels = load_classification_frames(str(path))  # (N, C, V)
    uncertain = poses[:, 2] < confidence_threshold
    poses[:, 0][uncertain] = poses[:, 1][uncertain] = np.nan
    clips = np.repeat(poses[:, :, np.newaxis, :, np.newaxis], n_frames, axis=2)
    clips[:, 1] *= -1  # y is flipped, as in recordings and bouts
    return clips, labels.astype(np.int64)


def prepare_dataset(
    classification_files: List[str | Path],
    config: TrainingConfig,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build ``(train_loader, val_loader)`` from *classification_files*.

    Accepts both HDF5 classification files (legacy) and numpy pose files
    exported by the Annotation panel (``*_pose.npy`` paired with
    ``*_labels.npy``).  The two formats can be mixed freely in one call, also with
    a classification_frames.h5, whose frames become clips that stand still.
    Behaviours are matched by name: numpy files take theirs from ``*_schema.json``.

    **Numpy path** (``*_pose.npy``): each file is treated as a continuous
    recording ``(C, T_total, V, M)``.  A :class:`~poser.core.dataset.PoseDataset`
    is created per file with ``preprocess_frame=True`` so that windowing,
    centering, alignment, and padding all happen lazily inside
    ``__getitem__``.  Frames near video boundaries are reflect-padded rather
    than zero-padded.  Each recording is read into memory in full and kept
    there as float32, so memory use grows with the total number of frames.
    A :class:`torch.utils.data.ConcatDataset` combines the per-file datasets.

    **HDF5 legacy path** (``*.h5 / *.hdf5``): bouts are pre-extracted via
    ``classification_data_to_bouts`` and concatenated, then wrapped in a
    single ``PoseDataset``.

    Parameters
    ----------
    classification_files:
        Paths to HDF5 files **or** ``*_pose.npy`` files.  For numpy files the
        matching ``*_labels.npy`` must exist in the same directory.
    config:
        A :class:`~poser.training.config.TrainingConfig` instance.
    num_workers:
        Workers for :class:`torch.utils.data.DataLoader`.
    pin_memory:
        Pin memory for CUDA training.

    Returns
    -------
    train_loader, val_loader
        ``val_loader`` is ``None`` when ``config.trainer.val_split == 0``.
    """
    dcfg = config.data
    tcfg = config.trainer
    mcfg = config.model

    # Both settings count the channels, so 2 in either of them means x and y only.
    dcfg.C = mcfg.in_channels = min(dcfg.C, mcfg.in_channels)
    if dcfg.C < 2:
        raise ValueError(
            "Training needs x and y, but the config asks for one channel. Set C and "
            "in_channels (num_channels in older configs) to 2, or to 3 to use the "
            "confidence too."
        )

    centred_and_aligned = {"center", "align"} <= set(dcfg.steps)
    if centred_and_aligned and dcfg.center_node == dcfg.head_node:
        log.warning(
            "Animals are not turned to face the same way, although alignment is on: "
            "center_node and head_node are both %d. Set them to two different body "
            "points in the config.",
            dcfg.center_node,
        )

    numpy_datasets: List[PoseDataset] = []    # one per *_pose.npy or frames file
    recordings: list[tuple[Path, BehaviourSchema | None]] = []  # the same files
    hdf5_bouts:    List[np.ndarray]   = []
    hdf5_labels:   List[np.ndarray]   = []

    for fpath in classification_files:
        fpath = Path(fpath)

        # ── numpy continuous-recording format (*_pose.npy) ───────────
        if fpath.name.endswith("_pose.npy"):
            labels_path = fpath.parent / (fpath.stem[: -len("_pose")] + "_labels.npy")
            if not labels_path.exists():
                log.warning("No labels file for %s — skipping.", fpath)
                continue
            try:
                # (C, T_total, V, M), with y flipped as in HDF5 bouts and decoding
                pose   = mirror_y(np.load(fpath))
                lbl    = np.load(labels_path)  # (T_total,) int
                schema = BehaviourSchema.from_recording(fpath)
            except Exception as exc:
                log.warning("Skipping %s: %s", fpath, exc)
                continue

            if dcfg.confidence_threshold and len(pose) > 2:  # x, y and confidence
                pose = pose.astype(np.float32)  # whole numbers cannot hold NaN
                pose[:2, pose[2] < dcfg.confidence_threshold] = np.nan

            ds = PoseDataset(
                data=pose[: dcfg.C],
                labels=lbl.astype(np.int64),
                preprocess_frame=True,
                window_size=dcfg.T,
                transform=dcfg.steps,
                T=dcfg.T2,
                augmentation=config.augmentation,
                center_node=dcfg.center_node,
                head_node=dcfg.head_node,
                num_class=mcfg.num_class,
                C=dcfg.C,
            )
            numpy_datasets.append(ds)
            recordings.append((fpath, schema))
            log.info("Registered numpy recording %s — %d frames.", fpath.name, len(lbl))
            continue

        # ── legacy HDF5 format ────────────────────────────────────────
        try:
            classification_data = read_classification_h5(fpath)
            # Without bouts it holds single frames, or nothing to train on.
            frames = None
            if not classification_data:
                frames = _still_clips(fpath, dcfg.T2, dcfg.confidence_threshold)
        except Exception as exc:
            log.warning("Skipping %s: %s", fpath, exc)
            continue

        if frames is not None:
            clips, frame_labels = frames
            ds = PoseDataset(
                data=clips[:, : dcfg.C],
                labels=frame_labels,
                transform=dcfg.steps,
                T=dcfg.T2,
                augmentation=config.augmentation,
                center_node=dcfg.center_node,
                head_node=dcfg.head_node,
                num_class=mcfg.num_class,
                C=dcfg.C,
            )
            numpy_datasets.append(ds)
            recordings.append((fpath, None))
            log.info("Loaded %d single frames from %s", len(clips), fpath.name)
            continue

        for individual in classification_data.values():
            for bout in individual.values():
                uncertain = bout["ci"] < dcfg.confidence_threshold
                bout["coords"][uncertain, 1:] = np.nan  # columns frame, y, x

        # coords are stored flat as (V * T, 3), so only the node count the file
        # was written with un-flattens them; config.model.num_nodes is a default.
        n_nodes = next(
            (
                bout["n_nodes"]
                for individual in classification_data.values()
                for bout in individual.values()
            ),
            mcfg.num_nodes,
        )

        bouts, labels = classification_data_to_bouts(
            classification_data,
            C=dcfg.C,
            T=dcfg.T,
            V=n_nodes,
            M=dcfg.M,
            fps=dcfg.fps,
            denominator=dcfg.denominator,
            # Repeats a bout up to T2. "pad_flip" pads in PoseDataset instead.
            T2=None if "pad_flip" in dcfg.steps else dcfg.T2,
        )
        kept = ~np.isin(labels, dcfg.labels_to_ignore)
        bouts, labels = bouts[kept], labels[kept]
        if bouts is not None and len(bouts) > 0:
            hdf5_bouts.append(bouts)
            hdf5_labels.append(labels)
            log.info("Loaded %d bouts from %s", len(bouts), fpath.name)

    _match_behaviours_by_name(recordings, numpy_datasets, config)
    for ds in numpy_datasets:  # every label in use needs a class
        mcfg.num_class = max(mcfg.num_class, int(ds.labels.max(initial=0)) + 1)

    # ── Assemble full dataset ─────────────────────────────────────────
    all_datasets: List = list(numpy_datasets)

    if hdf5_bouts:
        X = np.concatenate(hdf5_bouts, axis=0)   # (N, C, T2, V, M)
        names = np.concatenate(hdf5_labels, axis=0).tolist()  # (N,) behaviour names
        index_of = {name: idx for idx, name in config.behaviour_schema.labels.items()}
        unknown = sorted(set(names) - set(index_of))
        if unknown:
            raise ValueError(
                f"Behaviour names {unknown} in the HDF5 files are not in "
                f"config.behaviour_schema.labels ({sorted(index_of)})."
            )
        y = np.array([index_of[name] for name in names], dtype=np.int64)  # (N,)
        log.info("HDF5 bouts: %d  |  classes: %s", len(X), np.unique(y))
        hdf5_ds = PoseDataset(
            data=X,
            labels=y,
            transform=dcfg.steps,
            augmentation=config.augmentation,
            center_node=dcfg.center_node,
            head_node=dcfg.head_node,
            num_class=mcfg.num_class,
            T=dcfg.T2,
            C=dcfg.C,
        )
        all_datasets.append(hdf5_ds)

    if not all_datasets:
        raise ValueError(
            "No valid data found in the supplied files. "
            "Check that files exist and that *_pose.npy files have matching *_labels.npy."
        )

    full_dataset = ConcatDataset(all_datasets) if len(all_datasets) > 1 else all_datasets[0]

    # Validation reads the same arrays through shallow copies with augmentation
    # off, so an unchanged model scores the same on every pass. Clearing the
    # flag on the shared datasets would switch training augmentation off too.
    eval_datasets: List = []
    for ds in all_datasets:
        eval_ds = copy.copy(ds)
        eval_ds.augment = False
        eval_datasets.append(eval_ds)
    eval_dataset = ConcatDataset(eval_datasets) if len(eval_datasets) > 1 else eval_datasets[0]

    # ── Auto-detect num_nodes and in_channels from data shape ─────────
    # When layout='auto' (default), the model needs to know V and C before
    # it can build the fully-connected graph.  Read them from the first dataset
    # and write them back into the config so from_training_config gets the
    # right values.
    if mcfg.layout == "auto" and numpy_datasets:
        ds0 = numpy_datasets[0]
        if hasattr(ds0, "V") and ds0.V is not None:
            log.info(
                "Auto layout: setting num_nodes=%d from data shape (was %d).",
                ds0.V, mcfg.num_nodes,
            )
            mcfg.num_nodes = ds0.V
        if hasattr(ds0, "C") and ds0.C is not None:
            log.info(
                "Auto layout: setting in_channels=%d from data shape (was %d).",
                ds0.C, mcfg.in_channels,
            )
            mcfg.in_channels = ds0.C
    elif mcfg.layout == "auto" and hdf5_bouts:
        # HDF5 path: shape is (N, C, T, V, M)
        ds0 = all_datasets[-1]  # hdf5_ds was appended last
        if hasattr(ds0, "data") and ds0.data is not None and ds0.data.ndim == 5:
            _, C_det, _, V_det, _ = ds0.data.shape
            log.info("Auto layout: setting num_nodes=%d, in_channels=%d from HDF5 data.", V_det, C_det)
            mcfg.num_nodes = V_det
            mcfg.in_channels = C_det

    # Collect all labels for class weighting (needed before split)
    all_labels_list: List[np.ndarray] = []
    for ds in all_datasets:
        if hasattr(ds, "labels"):
            all_labels_list.append(ds.labels)
    y_all = np.concatenate(all_labels_list, axis=0) if all_labels_list else np.array([], dtype=np.int64)

    # ── Train / val split ─────────────────────────────────────────────
    val_split = tcfg.val_split
    n_total = len(full_dataset)
    n_val   = max(1, int(n_total * val_split)) if val_split > 0 else 0
    n_train = n_total - n_val

    if n_train < 1:
        # Dataset too small to split (e.g. single-file smoke-test).
        # Reuse the full dataset for both train and val so nothing crashes.
        log.warning(
            "Dataset too small (%d samples) to split at val_split=%.2f — "
            "reusing full dataset for both train and val.",
            n_total, val_split,
        )
        train_ds = full_dataset
        val_ds   = eval_dataset
        n_train  = n_total
    elif n_val > 0:
        generator = torch.Generator().manual_seed(tcfg.seed)
        train_ds, val_ds = random_split(full_dataset, [n_train, n_val], generator=generator)
        val_ds = Subset(eval_dataset, val_ds.indices)
        if (y_all[val_ds.indices] < 0).all():
            # There would be no val_loss, which training needs to know when to stop.
            raise ValueError(
                "None of the labelled frames fell into the validation part. "
                "Label more bouts, or raise val_split in the config."
            )
    else:
        train_ds, val_ds = full_dataset, None

    # ── Weighted sampler (class-balance, enabled by default) ────────────
    # ideal_sample_no inflates the virtual epoch — rare classes get
    # proportionally more draws, matching the legacy ZebData behaviour.
    sampler = None
    if tcfg.weighted_random_sampler and len(y_all) > 0:
        train_idx = (
            train_ds.indices
            if isinstance(train_ds, Subset)
            else np.arange(len(train_ds))
        )
        # Use modulo so the full-dataset-reuse path (train_ds == full_dataset)
        # never overflows y_all when n_train == n_total.
        y_train = y_all[np.asarray(train_idx) % len(y_all)]
        # Give unlabelled frames (-1) zero sampling weight — they are ignored
        # by the loss function and should not distort class-balance sampling.
        labelled_mask = y_train >= 0
        counts = np.bincount(y_train[labelled_mask].clip(0), minlength=mcfg.num_class)
        counts = np.where(counts == 0, 1, counts)   # avoid 1/0 for absent classes
        w_per_sample = np.where(
            labelled_mask,
            1.0 / counts[y_train.clip(0)],
            0.0,
        )
        sample_weights = torch.from_numpy(w_per_sample).float()
        num_samples = dcfg.ideal_sample_no if dcfg.ideal_sample_no is not None else len(train_ds)
        log.info("WeightedRandomSampler: num_samples=%d (ideal_sample_no=%s)",
                 num_samples, dcfg.ideal_sample_no)
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=num_samples,
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader: Optional[DataLoader] = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=tcfg.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return train_loader, val_loader

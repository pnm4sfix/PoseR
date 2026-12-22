"""Save the labelled bouts of recordings as the files that a decoder is trained on."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import numpy as np

from .io import animal_file_stem, read_coords
from .preprocessing import fill_missing
from .session import SessionEntry

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    """The training files to save for the recordings of a session."""

    animals: dict[str, tuple[SessionEntry, str]]  # stem of the files -> whose they are
    left_out: list[str]  # what cannot be used, one line each with the reason


def plan_training_files(entries: list[SessionEntry]) -> TrainingPlan:
    """Find the animals with a labelled bout and name their files.

    Reads the poses that are not loaded yet. A recording with the name of an earlier
    one gets its folder in front, and a number behind if needed. Fish and fish count
    as the same name, because they are the same file on most Mac and Windows disks.
    """
    animals: dict[str, tuple[SessionEntry, str]] = {}
    taken: set[str] = set()  # the stems of the animals, in lower case
    left_out = []
    for entry in entries:
        labelled = [b for b in entry.bouts if b.get("label", -1) >= 0]
        if not labelled:
            left_out.append(f"{entry.stem}: no bout is labelled")
            continue
        if not entry.coords_data:
            try:
                entry.coords_data = read_coords(entry.pose_path)
            except Exception:
                log.warning("Cannot read %s", entry.pose_path, exc_info=True)
                left_out.append(f"{entry.stem}: its pose file cannot be read")
                continue
        found = []
        for individual in dict.fromkeys(entry.individual_of(b) for b in labelled):
            if individual in entry.coords_data:
                found.append(individual)
            else:
                left_out.append(f"{entry.stem}: its poses do not hold {individual}")
        name = entry.stem
        folder = Path(entry.pose_path).parent.name
        for number in count(1):
            stems = [name]
            if len(found) > 1:
                stems = [animal_file_stem(name, individual) for individual in found]
            if taken.isdisjoint(stem.lower() for stem in stems):
                break
            name = f"{folder}_{entry.stem}" + (f"_{number}" if number > 1 else "")
        animals.update(zip(stems, [(entry, individual) for individual in found]))
        taken.update(stem.lower() for stem in stems)
    return TrainingPlan(animals, left_out)


def save_planned_files(
    plan: TrainingPlan, behaviour_labels: dict[int, str], out: Path
) -> list[Path]:
    """Save the files of a plan in the folder out; return the *_pose.npy files."""
    for stem, (entry, individual) in plan.animals.items():
        save_training_files(entry, individual, entry.bouts, behaviour_labels, out, stem)
    return [out / f"{stem}_pose.npy" for stem in plan.animals]


def save_training_files(
    entry: SessionEntry,
    individual: str,
    bouts: list[dict],
    behaviour_labels: dict[int, str],
    out: Path,
    stem: str,
) -> str:
    """Save one animal's pose, labels and schema; return a line about each file.

    Args:
        bouts: Bouts of the recording. Those of other animals are left out.
        stem: The files are <stem>_pose.npy, <stem>_labels.npy and <stem>_schema.json.
    """
    ind_data = entry.coords_data[individual]
    bouts = [b for b in bouts if entry.individual_of(b) == individual]

    channels = [np.array(ind_data[key]) for key in ("x", "y", "ci")]  # each (V, T)
    _, T = channels[0].shape
    # (C, V, T) to (C, T, V, M=1)
    pose = fill_missing(np.stack(channels)).swapaxes(1, 2)[..., np.newaxis]
    labels = _label_frames(bouts, T)
    schema = dict(behaviour_labels)  # label 0 is always "other"

    np.save(str(out / f"{stem}_pose.npy"), pose)
    np.save(str(out / f"{stem}_labels.npy"), labels)
    with open(out / f"{stem}_schema.json", "w") as fh:
        json.dump({str(k): v for k, v in schema.items()}, fh, indent=2)

    labelled_frames = int((labels > 0).sum())
    unlabelled_frames = int((labels == -1).sum())
    _warn_of_cut_bouts(bouts, T)
    log.info(
        "Saved training data from %s (individual %s) to %s_pose.npy, "
        "%s_labels.npy and %s_schema.json: pose %s (C, T, V, M), %d/%d frames "
        "labelled, %d unlabelled (-1), schema %s",
        entry.pose_path,
        individual,
        out / stem,
        out / stem,
        out / stem,
        pose.shape,
        labelled_frames,
        T,
        unlabelled_frames,
        schema,
    )
    values, counts = np.unique(labels, return_counts=True)
    log.debug(
        "Saved frames per label: %s", dict(zip(values.tolist(), counts.tolist()))
    )
    return (
        f"  {stem}_pose.npy    \u2014 shape {pose.shape}  (C, T, V, M)\n"
        f"  {stem}_labels.npy  \u2014 {labelled_frames}/{T} frames labelled"
        + (f", {unlabelled_frames} unlabelled (-1)" if unlabelled_frames else "") + "\n"
        f"  {stem}_schema.json \u2014 {len(schema)} classes\n"
    )


def _label_frames(bouts: list[dict], n_frames: int) -> np.ndarray:
    """Return the label of every frame."""
    # -1 = detected but unlabelled (ignored during training)
    #  0 = other (not in any bout, or in a bout labelled other)
    # >0 = class label
    labels = np.zeros(n_frames, dtype=np.int64)
    for b in bouts:
        lbl = b.get("label", -1)
        start = max(0, int(b["start"]))
        end = min(n_frames, int(b["end"]))
        labels[start:end] = lbl  # -1 preserved for unlabelled bouts
    return labels


def _warn_of_cut_bouts(bouts: list[dict], n_frames: int) -> None:
    """Log a warning if a bout ends after the last frame."""
    last_end = max(int(b["end"]) for b in bouts)
    if last_end > n_frames:
        log.warning(
            "Training labels have %d frames, shorter than the last bout end %d; "
            "bout frames from %d on are not saved",
            n_frames,
            last_end,
            n_frames,
        )

"""
Pose data I/O — pure functions, no napari dependency.

Supports:
  * DeepLabCut  (.h5 / .csv)
  * SLEAP       (.h5)
  * PoseR-native (.h5 via PyTables)

All readers return a coords_data dict::

    {
        individual_key: {
            "x":  DataFrame or ndarray  (n_nodes × n_frames),
            "y":  DataFrame or ndarray  (n_nodes × n_frames),
            "ci": DataFrame or ndarray  (n_nodes × n_frames),
        },
        ...
    }
"""

from __future__ import annotations

import logging
import os
import re
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import tables as tb

from .exceptions import (
    BehaviourWriteError,
    PoseFormatError,
    UnsupportedFormatError,
)

PathLike = Union[str, Path]

log = logging.getLogger(__name__)


def read_dlc(
    h5_file: PathLike,
    *,
    clean: bool = False,
    confidence_threshold: float = 0.8,
    bodypoints: Optional[list[str]] = None,
) -> Dict:
    """Read a DeepLabCut .h5 or .csv pose file.

    Args:
        clean: Mask x and y below confidence_threshold, then interpolate
            across the gaps. ci is returned unmodified.
        bodypoints: Bodypart names to keep. None keeps all.

    Returns:
        Mapping of individual to {"x", "y", "ci"}, each a (V, T) DataFrame
        of nodes by frames.

    Raises:
        ValueError: If the file extension is not .h5, .hdf5 or .csv.
    """
    h5_file = str(h5_file)
    if h5_file.endswith((".h5", ".hdf5")):
        dlc_data = pd.read_hdf(h5_file)
    elif h5_file.endswith(".csv"):
        # Multi-animal files have a fourth header row, "individuals".
        row_names = pd.read_csv(h5_file, header=None, nrows=4, usecols=[0])[0]
        header = [0, 1, 2, 3] if "individuals" in row_names.values else [0, 1, 2]
        dlc_data = pd.read_csv(h5_file, header=header, index_col=0)
        if dlc_data.index.name == "0":
            # pandas takes an empty frame 0 for a row that names the index.
            dlc_data = dlc_data.reindex([0, *dlc_data.index])
    else:
        raise ValueError(f"Unsupported DLC file format: {h5_file}")

    data_t = dlc_data.transpose().reset_index()
    if "individuals" not in data_t:
        log.debug(
            "DLC levels %s have no 'individuals'; reading it as one animal",
            list(dlc_data.columns.names),
        )
        data_t.insert(0, "individuals", "individual1")

    coords_data: Dict = {}
    for individual in data_t.individuals.unique():
        if bodypoints is not None:
            indv = data_t[
                (data_t.individuals == individual)
                & (data_t.bodyparts.isin(bodypoints))
            ]
        else:
            indv = data_t[data_t.individuals == individual].copy()

        x = indv.loc[indv.coords == "x", 0:].reset_index(drop=True)
        y = indv.loc[indv.coords == "y", 0:].reset_index(drop=True)
        ci = indv.loc[indv.coords == "likelihood", 0:].reset_index(drop=True)

        if clean:
            x[ci < confidence_threshold] = np.nan
            y[ci < confidence_threshold] = np.nan
            x = x.interpolate(axis=1)
            y = y.interpolate(axis=1)

        coords_data[individual] = {"x": x, "y": y, "ci": ci}

    return coords_data


def read_sleap(h5_file: PathLike) -> Dict:
    """Read a SLEAP analysis .h5 file.

    It holds tracks, (individuals, 2, V, T), and point_scores,
    (individuals, V, T). The animals are named ind1, ind2, ... in that order.
    A file with one group per individual, each with x, y and ci, is read too.

    Returns:
        Mapping of individual to {"x", "y", "ci"}, each a (V, T) array.

    Raises:
        PoseFormatError: If the file holds no animals.
    """
    coords_data: Dict = {}
    with tb.open_file(str(h5_file), mode="r") as f:
        if "/tracks" in f:
            tracks = f.root.tracks[:].astype(float)
            if "/point_scores" in f:
                scores = f.root.point_scores[:].astype(float)
            else:
                scores = np.ones_like(tracks[:, 0])
            for i, ((x, y), ci) in enumerate(zip(tracks, scores), start=1):
                coords_data[f"ind{i}"] = {"x": x, "y": y, "ci": ci}
        else:
            for ind in f.list_nodes("/", classname="Group"):
                coords_data[ind._v_name] = {
                    "x": ind.x[:],
                    "y": ind.y[:],
                    "ci": ind.ci[:],
                }
    if not coords_data:
        raise PoseFormatError(f"{h5_file} holds no animals.")
    return coords_data


def read_poser_coords(h5_file: PathLike) -> Dict:
    """Read a PoseR-native coords .h5 file, one group per individual.

    Each group holds a coords array of shape (3, V, T) ordered x, y, ci.

    Returns:
        Mapping of individual to {"x", "y", "ci"}, each a (V, T) array.

    Raises:
        PoseFormatError: If the file holds no animals.
    """
    coords_data: Dict = {}
    with tb.open_file(str(h5_file), mode="r") as f:
        for ind in f.list_nodes("/"):
            arr = ind.coords[:]
            coords_data[ind._v_name] = {
                "x": arr[0],
                "y": arr[1],
                "ci": arr[2],
            }
    if not coords_data:
        raise PoseFormatError(f"{h5_file} holds no animals.")
    return coords_data


def _without_uncertain_points(
    coords_data: Dict, confidence_threshold: Optional[float]
) -> Dict:
    """Make points below confidence_threshold missing: their x and y become NaN."""
    if not confidence_threshold:
        return coords_data
    for coords in coords_data.values():
        uncertain = coords["ci"] < confidence_threshold
        coords["x"][uncertain] = np.nan
        coords["y"][uncertain] = np.nan
    return coords_data


def read_coords(
    h5_file: PathLike,
    *,
    clean: bool = False,
    confidence_threshold: Optional[float] = None,
    bodypoints: Optional[list[str]] = None,
) -> Dict:
    """Read a pose file, detecting its format.

    A name containing poser_coords goes straight to the PoseR-native reader.
    Anything else is tried as DeepLabCut, then SLEAP, then PoseR-native.

    Args:
        clean, bodypoints: For DeepLabCut files only, see read_dlc.
        confidence_threshold: x and y of points below it become NaN, or are filled
            in by clean. None keeps every point, and clean then uses 0.8.

    Returns:
        Mapping of individual to {"x", "y", "ci"}.

    Raises:
        PoseFormatError: If no reader recognises the file. The message names
            what each reader rejected it for.
    """
    if "poser_coords" in str(h5_file):
        coords_data = read_poser_coords(h5_file)
        return _without_uncertain_points(coords_data, confidence_threshold)

    attempts = {
        "DeepLabCut": partial(
            read_dlc,
            h5_file,
            clean=clean,
            confidence_threshold=(
                0.8 if confidence_threshold is None else confidence_threshold
            ),
            bodypoints=bodypoints,
        ),
        "SLEAP": partial(read_sleap, h5_file),
        "PoseR-native": partial(read_poser_coords, h5_file),
    }

    failures: list[str] = []
    last_exc: Optional[Exception] = None
    for fmt, reader in attempts.items():
        try:
            coords_data = reader()
        except Exception as exc:
            # Format probe: any parse failure just means "not this format".
            last_exc = exc
            log.debug("%s reader rejected %s: %s", fmt, h5_file, exc)
            failures.append(f"{fmt}: {type(exc).__name__}: {exc}")
        else:
            if clean and fmt == "DeepLabCut":
                return coords_data  # read_dlc has filled uncertain points in
            return _without_uncertain_points(coords_data, confidence_threshold)

    raise PoseFormatError(
        f"{h5_file} is not a readable pose file. Tried:\n  " + "\n  ".join(failures)
    ) from last_exc



def read_classification_h5(filepath: PathLike) -> Dict:
    """Read a PoseR classification .h5 file.

    Returns:
        {individual: {behaviour: bout}}. An individual is an int if it was saved
        under a number, otherwise its name. bout has keys classification,
        coords, ci, start, stop and n_nodes. coords is (n, 3) and ci is (n,),
        with n the number of nodes times frames in that bout.

    Note:
        Behaviour keys are 1-based. The on-disk table numbers behaviours from
        zero and this adds one, so they do not match the array names in the
        file.
    """
    classification_data: Dict = {}
    with tb.open_file(str(filepath), mode="r") as f:
        for group_name in f.root.__getattr__("_v_groups"):
            ind = f.root[group_name]
            behaviour_dict: Dict = {}
            arrays = {int(a.name): a for a in f.list_nodes(ind, classname="Array")}

            table = f.list_nodes(ind, classname="Table")[0]

            behaviours, classifications, starts, stops, node_counts = [], [], [], [], []
            for row in table.iterrows():
                behaviours.append(row["number"])
                classifications.append(row["classification"])
                starts.append(row["start"])
                stops.append(row["stop"])
                node_counts.append(row["n_nodes"])

            for bhv, cls, start, stop, n_nodes in zip(
                behaviours, classifications, starts, stops, node_counts
            ):
                behaviour_dict[bhv + 1] = {
                    "classification": cls.decode("utf-8") if isinstance(cls, bytes) else cls,
                    "coords": arrays[bhv][:, :3],
                    "start": int(start),
                    "stop": int(stop),
                    "ci": arrays[bhv][:, 3],
                    "n_nodes": int(n_nodes),
                }

            individual = int(group_name) if group_name.isdigit() else group_name
            classification_data[individual] = behaviour_dict

    return classification_data


def save_to_h5(
    classification_data: Dict,
    video_file: PathLike,
    n_nodes: int,
    behaviour_schema,  # PyTables IsDescription subclass
) -> str:
    """Write classification_data to a PoseR .h5 file.

    An existing file there is replaced, so labels can be corrected and saved
    again. If saving fails, it stays as it was.

    Args:
        classification_data: {individual: {behaviour: bout}}, where bout has
            keys classification, coords, ci, start and stop.
        video_file: Names the output, which is <video_file>_classification.h5.
        behaviour_schema: PyTables IsDescription subclass defining the label
            table schema.

    Returns:
        Path to the written file, relative if video_file was relative.
    """
    filename = str(video_file) + "_classification.h5"
    unfinished = filename + ".tmp"
    with tb.open_file(unfinished, mode="w", title="classification") as f:
        for ind, ind_subset in classification_data.items():
            ind_group = f.create_group("/", str(ind), f"Individual{ind}")
            ind_table = f.create_table(
                ind_group, "labels", behaviour_schema, f"Individual {ind} Behaviours"
            )

            for behaviour, data in ind_subset.items():
                try:
                    arr = data["coords"]
                    ci = data["ci"]
                    array = np.concatenate((arr, ci.reshape(-1, ci.shape[0]).T), axis=1)
                    f.create_array(ind_group, str(behaviour), array, f"Behaviour{behaviour}")
                    row = ind_table.row
                    row["number"] = behaviour
                    row["classification"] = data["classification"]
                    row["n_nodes"] = n_nodes
                    row["start"] = data["start"]
                    row["stop"] = data["stop"]
                    row.append()
                    ind_table.flush()
                except Exception as exc:
                    raise BehaviourWriteError(
                        f"Could not write behaviour {behaviour} for "
                        f"individual {ind} to {filename}: {exc}"
                    ) from exc

    os.replace(unfinished, filename)
    return filename


def save_coords_to_h5(coords_data: Dict, video_file: PathLike) -> str:
    """Write coords_data to <video_file>_poser_coords.h5 with save_coords_as.

    Returns:
        Path to the written file, relative if video_file was relative.
    """
    return save_coords_as(coords_data, str(video_file) + "_poser_coords.h5")


def animal_file_stem(stem: str, individual: str) -> str:
    """Return <stem>_<individual>, with _ for characters that Windows forbids."""
    return f"{stem}_" + re.sub(r'[<>:"/\\|?*]', "_", individual)


def save_coords_as(coords_data: Dict, path: PathLike) -> str:
    """Write coords_data to a PoseR-native coords .h5 file at path.

    An existing file there is replaced, so pose estimation can be run again
    on the same video.

    Args:
        coords_data: {individual: {"x", "y", "ci"}}, each (V, T).

    Returns:
        path, as a string.
    """
    filename = str(path)
    with tb.open_file(filename, mode="w", title="coords") as f:
        for ind, data in coords_data.items():
            ind_group = f.create_group("/", str(ind), f"Individual{ind}")
            coords_array = np.array([data["x"], data["y"], data["ci"]])
            f.create_array(ind_group, "coords", coords_array, "Coordinates")

    return filename


def convert_dlc_to_ctvm(dlc_file: PathLike) -> np.ndarray:
    """Convert a DeepLabCut .h5 or .csv file to a (C, T, V, M) array.

    C is 3 (x, y, ci), T frames, V bodyparts, M individuals.

    Raises:
        UnsupportedFormatError: If the extension is not .h5, .hdf5 or .csv.
    """
    dlc_file = str(dlc_file)
    if not dlc_file.endswith((".h5", ".hdf5", ".csv")):
        raise UnsupportedFormatError(f"Unsupported file format: {dlc_file}")

    individuals = read_dlc(dlc_file).values()
    CVTM = np.stack([[ind["x"], ind["y"], ind["ci"]] for ind in individuals], axis=-1)
    CTVM = np.swapaxes(CVTM, 1, 2)
    return CTVM

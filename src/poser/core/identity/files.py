"""Read mask files and write the named animals."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from ..exceptions import IdentityError
from ..io import save_coords_as
from ..schemas.identity import Masks
from .project import IdentityProject
from .recording import find_shrink

BODY_POINTS = ("head", "centre", "tail")


def read_mask_files(paths: Iterable[Path]) -> Masks:
    """Read the outlines of all animals in a video.

    Args:
        paths: Images in which every animal has its own number or colour, on black: one
            file for each, or TIFF files that hold many. Or .npz files, one per animal.

    Raises:
        IdentityError: If a file is something else, or does not fit to the others.
    """
    paths = [Path(path) for path in paths]
    if any(path.suffix.lower() == ".npz" for path in paths):
        return _read_animal_files(paths)
    return Masks(_read_images(paths))


def _read_images(paths: list[Path]) -> np.ndarray:
    """Read mask images as (moments, H, W), in the order of their names.

    Images of a sharp camera are made smaller at once, or they would fill the memory.
    """
    images, size, shrink = [], None, 1
    for path in sorted(paths, key=_split_numbers):
        try:
            if path.suffix.lower() in (".tif", ".tiff"):
                image = tifffile.imread(path)
            else:
                with Image.open(path) as file:
                    image = np.asarray(file)  # the numbers, if it has a colour table
        except (OSError, ValueError, tifffile.TiffFileError) as exc:
            raise IdentityError(
                f"{path.name} is not a mask image that PoseR can read: {exc}"
            ) from exc
        if image.dtype == np.uint8 and image.ndim == 3 and image.shape[-1] in (3, 4):
            image = _number_colours(image)
        if image.dtype.kind not in "bui" or image.ndim < 2:
            raise IdentityError(
                f"{path.name} is not a mask image. In a mask image, every animal has its "
                "own whole number or its own colour."
            )
        image = image.reshape(-1, *image.shape[-2:])
        if size is None:
            size, shrink = image.shape[1:], find_shrink(image)
        if image.shape[1:] != size:
            raise IdentityError(
                f"{path.name} has another size than the first image. Open all mask "
                "images of one video, and only those."
            )
        images.append(image[:, ::shrink, ::shrink].copy())
    return np.concatenate(images)


def _number_colours(image: np.ndarray) -> np.ndarray:
    """Give every colour of an (H, W, 3 or 4) image a number, and black the 0."""
    red, green, blue = np.moveaxis(image[..., :3].astype(np.uint32), -1, 0)
    colours = red << 16 | green << 8 | blue
    numbers, _ = pd.factorize(colours.ravel(), sort=True)
    return numbers.astype(np.uint16).reshape(colours.shape)


def _split_numbers(path: Path) -> list[str | int]:
    """Split a name so that mask_2 is sorted before mask_10."""
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdecimal() else part for part in parts]


def _read_animal_files(paths: list[Path]) -> Masks:
    """Read .npz files with the outlines of one animal each.

    The names of the files are not used: the animals of the first file are 1, and so on.
    Where two outlines overlap, the later file wins.

    Args:
        paths: Files with frame_ids (N,), packed_masks (N, bytes) as np.packbits writes
            them in little bit order, mask_shape, and metadata_json with nframes, the
            number of mask images, and frame_stride, the video frames between them.
    """
    images, frame_step = None, None
    for number, path in enumerate(paths, start=1):
        try:
            with np.load(path, allow_pickle=False) as file:
                height, width = file["mask_shape"].tolist()
                about = json.loads(str(file["metadata_json"]))
                shape, step = (about["nframes"], height, width), about["frame_stride"]
                moments, packed = file["frame_ids"].tolist(), file["packed_masks"]
        except (KeyError, ValueError) as exc:
            raise IdentityError(
                f"{Path(path).name} is not a mask file that PoseR can read: {exc}"
            ) from exc
        if images is None:
            images, frame_step = np.zeros(shape, np.uint8), step
        if (images.shape, frame_step) != (shape, step):
            raise IdentityError(
                f"{Path(path).name} belongs to another video than the first file. Open "
                "all mask files of one video, and only those."
            )
        outlines = np.unpackbits(
            packed, axis=1, count=height * width, bitorder="little"
        )
        for moment, outline in zip(moments, outlines):
            images[moment][outline.reshape(height, width) > 0] = number
    return Masks(images, frame_step)


def save_names(project: IdentityProject, path: str | Path) -> Path:
    """Write who is where: PoseR coords to an .h5 file, and a table beside it.

    Returns:
        The path of the table, the same as path but with the ending .csv.
    """
    recording = project.pipeline.recording
    table = make_table(project)
    coords = make_coords(table, recording.frame_count, recording.frame_step)
    save_coords_as(coords, path)
    table_path = Path(path).with_suffix(".csv")
    table.to_csv(table_path, index=False)
    return table_path


def make_table(project: IdentityProject) -> pd.DataFrame:
    """List every outline with its name and place in video pixels, one per row."""
    recording, piece = project.pipeline.recording, project.pipeline.piece
    head_right = project.pipeline.head_right
    names = np.array([*project.animals, ""])  # index -1 picks the empty name
    table = pd.DataFrame(
        {
            "frame": recording.moment * recording.frame_step,
            "animal": names[project.names.name[piece]],
            "confidence": project.names.confidence[piece],
            "head_confidence": np.maximum(head_right, 1 - head_right),
        }
    )
    places = recording.place_body_points(head_right)
    for point, part in enumerate(BODY_POINTS):
        table[f"{part}_x"], table[f"{part}_y"] = places[:, point].T
    return table


def make_coords(
    table: pd.DataFrame, frame_count: int, frame_step: int
) -> dict[str, dict[str, np.ndarray]]:
    """Convert a table to PoseR coords for the whole video.

    Masks exist only every frame_step frames. The frames between two neighbouring ones
    lie on a straight line. As long as an animal is hidden, its coords are NaN.

    Returns:
        {animal: {"x", "y", "ci"}}, each (V, T) with V head, centre and tail.
    """
    every_frame = np.arange(frame_count)
    coords = {}
    for animal, rows in table[table["animal"] != ""].groupby("animal"):
        frames = rows["frame"].to_numpy()
        is_seen = np.isin(every_frame, frames)
        for start in frames[:-1][np.diff(frames) == frame_step]:
            is_seen[start : start + frame_step] = True
        end = rows["confidence"] * rows["head_confidence"]
        columns = {
            "x": [rows[f"{point}_x"] for point in BODY_POINTS],
            "y": [rows[f"{point}_y"] for point in BODY_POINTS],
            "ci": [end, rows["confidence"], end],
        }
        coords[animal] = {
            key: np.stack([np.interp(every_frame, frames, v) for v in values])
            for key, values in columns.items()
        }
        for values in coords[animal].values():
            values[:, ~is_seen] = np.nan
    return coords

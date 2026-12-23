"""Read mask files and write the named animals."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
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
_MOST = 50  # numbers in a mask image; more are smooth edges, or a photograph
_SAMPLE = 20  # images that tell how large the animals are
# What tifffile and Pillow raise for files that are damaged or something else.
_UNREADABLE = (
    OSError,
    ValueError,
    IndexError,
    TypeError,
    SyntaxError,
    tifffile.TiffFileError,
)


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
    return _read_images(paths)


def _read_images(paths: list[Path]) -> Masks:
    """Read mask images in the order of their names.

    Images of a sharp camera are made smaller at once, or they would fill the memory.
    Images from the whole video decide how much, because the first one can be empty.
    """
    paths = sorted(paths, key=_split_name)
    some = paths[:: math.ceil(len(paths) / _SAMPLE)]
    sample = [
        number_animals(image, path.name)
        for path in some
        for image in _iter_images(path, math.ceil(_SAMPLE / len(some)))
    ]
    size, step = sample[0].shape, find_shrink(sample)
    images = []
    for path in paths:
        for image in _iter_images(path):
            if image.shape[:2] != size:
                raise IdentityError(
                    f"{path.name} has another size than the first image. Open all mask "
                    "images of one video, and only those."
                )
            images.append(number_animals(image[::step, ::step], path.name))
    return Masks(np.stack(images), full_size=size, pixel_step=step)


def _iter_images(path: Path, count: int | None = None) -> Iterator[np.ndarray]:
    """Read the images in a file one after the other, or only about count of them."""
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            with tifffile.TiffFile(path) as file:
                # OpenCV writes LZW, which tifffile cannot read alone, but Pillow can.
                if file.pages[0].compression != tifffile.COMPRESSION.LZW:
                    yield from _iter_tiff_images(file, count)
                    return
        with Image.open(path) as file:
            for number in _spread(getattr(file, "n_frames", 1), count):
                file.seek(number)
                # The numbers in a file with colours can be in any order. They only
                # count if the 0 is black.
                has_order = file.mode != "P" or not any(file.getpalette()[:3])
                yield np.asarray(file if has_order else file.convert("RGB"))
    except _UNREADABLE as exc:
        raise IdentityError(
            f"{path.name} is not a mask image that PoseR can read: {exc}"
        ) from exc


def _iter_tiff_images(
    file: tifffile.TiffFile, count: int | None
) -> Iterator[np.ndarray]:
    """Read the images in a TIFF file, also of a stack with only one entry for all."""
    if len(file.pages) > 1:
        for number in _spread(len(file.pages), count):
            yield file.pages[number].asarray()
    else:
        stack = file.asarray().reshape(-1, *file.pages[0].shape)
        yield from (stack[number] for number in _spread(len(stack), count))


def _spread(length: int, count: int | None) -> range:
    """Choose all places in a list, or about count of them from start to end."""
    return range(0, length, 1 if count is None else max(1, length // count))


def number_animals(image: np.ndarray, name: str) -> np.ndarray:
    """Give the numbers or colours in an image the numbers 0, 1, 2 and so on, (H, W).

    The smallest number and the darkest colour get the 0, which is the background.

    Args:
        image: Whole numbers, (H, W), or colours, (H, W, 3 or 4).
        name: What to call the image in a message.

    Raises:
        IdentityError: If this cannot be a mask image.
    """
    if image.ndim == 3 and image.shape[-1] in (3, 4) and image.dtype.kind == "u":
        red, green, blue = np.moveaxis(image[..., :3].astype(np.int64), -1, 0)
        image = red << 32 | green << 16 | blue
    # ImageJ also saves whole numbers as decimal ones.
    is_whole = image.dtype.kind in "iu" or (
        image.dtype.kind == "f" and (image == np.round(image)).all()
    )
    if image.ndim != 2 or not is_whole:
        raise IdentityError(
            f"{name} is not a mask image. In a mask image, every animal has its own "
            "whole number or its own colour."
        )
    numbers, values = pd.factorize(image.astype(np.int64).ravel(), sort=True)
    if len(values) > _MOST:
        raise IdentityError(
            f"{name} shows {len(values) - 1:,} animals. Save masks without smooth "
            "edges, as PNG or TIFF files and never as JPEG, and check that you did not "
            "choose pictures of the video."
        )
    if values[0] > 0:
        raise IdentityError(
            f"{name} has a background that is neither black nor the number 0. PoseR "
            "would take it for an animal."
        )
    return numbers.astype(np.uint8).reshape(image.shape)


def _split_name(path: Path) -> list[str | int]:
    """Split a name so that mask_2 is sorted before mask_10, and mask before both."""
    parts = re.split(r"(\d+)", path.stem.lower())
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

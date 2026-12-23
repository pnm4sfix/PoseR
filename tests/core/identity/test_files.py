"""Tests for poser.core.identity.files."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from poser.core.exceptions import IdentityError
from poser.core.identity.files import read_mask_files, save_names
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.io import read_coords
from poser.core.schemas.identity import IdentityConfig, Masks, PieceNames

from ...conftest import FRAME_STEP, LENGTH, MOMENTS, SCALE


def _write_mask_file(path, outlines: np.ndarray, moments: list[int], **about) -> None:
    np.savez(
        path,
        frame_ids=np.array(moments),
        packed_masks=np.packbits(
            outlines.reshape(len(outlines), -1), axis=1, bitorder="little"
        ),
        mask_shape=np.array(outlines.shape[1:]),
        metadata_json=json.dumps({"nframes": 4, "frame_stride": 12, **about}),
    )


def test_mask_files_become_one_image_per_moment(tmp_path):
    first, second = np.zeros((2, 3, 5), bool), np.zeros((1, 3, 5), bool)
    first[:, 0, 1:4] = True
    second[0, 0, 3:] = True
    paths = [tmp_path / "one.npz", tmp_path / "two.npz"]
    _write_mask_file(paths[0], first, [0, 2])
    _write_mask_file(paths[1], second, [2])

    masks = read_mask_files(paths)

    assert masks.frame_step == 12
    assert masks.images.shape == (4, 3, 5)
    assert masks.images[0, 0].tolist() == [0, 1, 1, 1, 0]
    assert masks.images[2, 0].tolist() == [0, 1, 1, 2, 2]  # the later file wins
    assert not masks.images[[1, 3]].any()


def test_wrong_mask_files_are_named(tmp_path):
    good, other = tmp_path / "good.npz", tmp_path / "other.npz"
    _write_mask_file(good, np.ones((1, 3, 5), bool), [0])

    np.savez(other, something=np.ones(3))
    with pytest.raises(IdentityError, match="other.npz is not a mask file"):
        read_mask_files([good, other])
    _write_mask_file(other, np.ones((1, 4, 5), bool), [0])
    with pytest.raises(IdentityError, match="other.npz belongs to another video"):
        read_mask_files([good, other])
    _write_mask_file(other, np.ones((1, 3, 5), bool), [9], nframes=10)
    with pytest.raises(IdentityError, match="other.npz belongs to another video"):
        read_mask_files([good, other])


def test_mask_images_are_read_in_the_order_of_their_names(tmp_path):
    images = np.zeros((4, 4, 6), np.uint8)
    for place, name in enumerate(("mask", "mask_1", "Mask_2", "mask_10")):
        images[place, place, 0], images[place, 3, 4:] = 1, 2
        file = Image.fromarray(images[place])
        # Some programs add colours, which are not always different.
        file.putpalette([0, 0, 0] + [255, 0, 0] * 255)
        file.save(tmp_path / f"{name}.png")

    masks = read_mask_files(sorted(tmp_path.glob("*.png"), reverse=True))

    assert masks.frame_step is None
    np.testing.assert_array_equal(masks.images, images)


def test_animals_can_have_colours_instead_of_numbers(tmp_path):
    colours = np.zeros((4, 6, 3), np.uint8)
    colours[0], colours[2, 3:] = (0, 200, 10), (255, 0, 0)
    Image.fromarray(colours).save(tmp_path / "1.png")

    [image] = read_mask_files([tmp_path / "1.png"]).images

    assert image[0].tolist() == [1] * 6
    assert image[2].tolist() == [0] * 3 + [2] * 3
    assert not image[[1, 3]].any()


def _write_colours(path: Path, images: np.ndarray) -> None:
    colours = np.array([[0, 0, 0], [0, 0, 256], [0, 1, 0]], np.uint16)
    tifffile.imwrite(path, colours[images], photometric="rgb")


def _write_one_by_one(path: Path, images: np.ndarray) -> None:
    for image in images:
        tifffile.imwrite(path, image, append=True)


@pytest.mark.parametrize(
    "write",
    [
        tifffile.imwrite,
        _write_one_by_one,
        _write_colours,
        lambda path, images: tifffile.imwrite(path, images.astype(np.int64)),
        lambda path, images: tifffile.imwrite(
            path, images * np.float32(1), imagej=True
        ),
        lambda path, images: tifffile.imwrite(path, images, truncate=True),
        lambda path, images: cv2.imwritemulti(str(path), list(images)),
    ],
    ids=["stack", "one by one", "colours", "64 bit", "ImageJ", "one entry", "OpenCV"],
)
def test_one_tiff_file_can_hold_all_mask_images(tmp_path, write):
    # Each program does it in another way.
    images = np.zeros((5, 5, 6), np.uint8)
    images[:, 1, 2:], images[1:, 3, :2] = 1, 2
    write(tmp_path / "masks.tif", images)

    masks = read_mask_files([tmp_path / "masks.tif"])

    np.testing.assert_array_equal(masks.images, images)


def test_large_mask_images_are_made_smaller_while_they_are_read(tmp_path):
    # 600 images of a camera with 12 million dots would need 7 GB. In the first image,
    # there is often no animal yet.
    images = np.zeros((3, 600, 800), np.uint8)
    images[1:, 100:200, 100:300] = 1
    for number, image in enumerate(images):
        Image.fromarray(image).save(tmp_path / f"{number}.png")

    masks = read_mask_files(sorted(tmp_path.glob("*.png")))

    np.testing.assert_array_equal(masks.images, images[:, ::6, ::6])
    assert (masks.full_size, masks.pixel_step) == ((600, 800), 6)


def test_an_animal_can_be_larger_than_the_background(tmp_path):
    image = np.ones((8, 10), np.uint8)
    image[:, :3], image[:, 8:] = 0, 2
    Image.fromarray(image).save(tmp_path / "1.png")

    [read] = read_mask_files([tmp_path / "1.png"]).images

    np.testing.assert_array_equal(read, image)


def test_a_colour_table_in_another_order_is_not_used(tmp_path):
    # Smaller PNG files can have a table in which an animal has the 0.
    colours = np.zeros((8, 10, 3), np.uint8)
    colours[1:3, 2:7], colours[5:, 1:4] = (60, 180, 75), (230, 25, 75)
    file = Image.fromarray(colours).quantize()
    assert np.asarray(file)[0, 0] != 0
    file.save(tmp_path / "1.png")

    [read] = read_mask_files([tmp_path / "1.png"]).images

    assert read[0, 0] == 0
    assert [read[1, 2], read[5, 1]] == [1, 2]


def test_a_background_that_is_not_black_is_refused(tmp_path):
    # The darkest animal became the background, and the background an animal.
    image = np.full((9, 9, 3), 255, np.uint8)
    image[2:4, 2:6] = 0, 0, 200
    Image.fromarray(image).save(tmp_path / "1.png")

    with pytest.raises(IdentityError, match="neither black nor the number 0"):
        read_mask_files([tmp_path / "1.png"])


def test_a_picture_that_is_no_mask_is_named(tmp_path):
    mask, other = tmp_path / "1.png", tmp_path / "2.png"
    Image.fromarray(np.eye(9, dtype=np.uint8)).save(mask)

    tifffile.imwrite(tmp_path / "chances.tif", np.full((9, 9), 0.5, np.float32))
    with pytest.raises(IdentityError, match="chances.tif is not a mask image"):
        read_mask_files([tmp_path / "chances.tif"])
    Image.fromarray(np.ones((9, 9), bool)).save(other)  # only black and white
    with pytest.raises(IdentityError, match="2.png is not a mask image"):
        read_mask_files([mask, other])
    Image.fromarray(np.arange(81, dtype=np.uint8).reshape(9, 9)).save(other)  # a photo
    with pytest.raises(IdentityError, match="2.png shows 80 animals"):
        read_mask_files([mask, other])
    Image.fromarray(np.eye(9, 8, dtype=np.uint8)).save(other)
    with pytest.raises(IdentityError, match="2.png has another size"):
        read_mask_files([mask, other])
    empty_tiff = b"II*\0" + bytes(4)  # the program was stopped while writing
    for name, content in (
        ("a.png", b"nothing"),
        ("b.tif", b"no"),
        ("c.tif", empty_tiff),
    ):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(IdentityError, match=f"{name} is not a mask image"):
            read_mask_files([tmp_path / name])


def test_saved_names_open_as_a_pose_file_and_as_a_table(cage, tmp_path):
    masks = cage.masks.copy()
    masks[18:22] = 0
    recording = Recording(Masks(masks), cage.video_path, IdentityConfig())
    project = IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])
    found = PieceNames(np.array([0, 1, 2, 0, 1, -1]), np.full(6, 0.8))
    project.pipeline.names = found
    project.pipeline.head_right[:] = 0.9
    project.give(1, 1)
    path = tmp_path / "cage.avi_identity_poser_coords.h5"

    table_path = save_names(project, path)

    table = pd.read_csv(table_path, keep_default_na=False)
    assert table["animal"].value_counts().to_dict() == {
        "A1": 36,
        "A2": 36,
        "A3": 18,
        "": 18,
    }
    assert table.loc[1, ["animal", "confidence"]].tolist() == ["A2", 1.0]

    saved = read_coords(str(path))
    assert list(saved) == ["A1", "A2", "A3"]
    x, ci = np.asarray(saved["A1"]["x"]), np.asarray(saved["A1"]["ci"])
    assert x.shape == (3, MOMENTS * FRAME_STEP)
    # The frames between two masks are filled in.
    middle = (x[1, 0] + x[1, FRAME_STEP]) / 2
    assert x[1, FRAME_STEP // 2] == pytest.approx(middle)
    # Nobody knows where a hidden animal is.
    assert np.isfinite(x[:, : 17 * FRAME_STEP]).all()
    assert np.isnan(x[:, 17 * FRAME_STEP + 1 : 22 * FRAME_STEP]).all()
    # Head and tail lie half a body from the centre, and are less sure.
    assert x[0, 0] - x[1, 0] == pytest.approx(LENGTH * SCALE / 2, rel=0.05)
    assert ci[:, 0].tolist() == pytest.approx([0.72, 0.8, 0.72])

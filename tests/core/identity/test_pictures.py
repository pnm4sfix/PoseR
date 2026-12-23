"""Tests for poser.core.identity.pictures."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest
import zarr

from poser.core.identity.pictures import AnimalPictures, CropBuilder
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks

from ...conftest import FRAME_STEP

SAME_VIEW = 3  # the views go from 3 frames before the moment to 4 after it


def _build(masks: np.ndarray, video_path) -> AnimalPictures:
    recording = Recording(Masks(masks, FRAME_STEP), video_path, IdentityConfig())
    piece = np.unique(recording.masks[recording.masks > 0])
    animal_of_picture = np.tile(piece, len(recording) // len(piece))
    return CropBuilder(IdentityConfig(), recording, animal_of_picture).build()


def _still_animal(folder, angle: float, zoom: int = 1):
    """Film one animal, with a dark mark on its left side near the head."""
    size, center = 160 * zoom, 80 * zoom
    turn = cv2.getRotationMatrix2D((center, center), -angle, 1.0)
    animal = np.full((size, size), 60, np.uint8)
    axes = (38 * zoom, 16 * zoom)
    cv2.ellipse(animal, (center, center), axes, 0, 0, 360, 150, -1)
    # Left of an animal that looks to the right is up, which is the smaller y.
    mark = (center + 14 * zoom, center - 7 * zoom)
    cv2.circle(animal, mark, 6 * zoom, 30, -1)
    outline = np.zeros((size, size), np.uint8)
    cv2.ellipse(outline, (center, center), axes, 0, 0, 360, 1, -1)
    animal = cv2.warpAffine(animal, turn, (size, size), borderValue=60)
    outline = cv2.warpAffine(outline, turn, (size, size), flags=cv2.INTER_NEAREST)
    path = folder / f"{angle}_{zoom}.zarr"
    zarr.save_array(str(path), np.repeat(animal[None], FRAME_STEP, axis=0))
    return outline[None], path


def _mark_side(image: np.ndarray) -> tuple[bool, bool]:
    """Tell if the darkest place is in the right half, and in the upper half."""
    smooth = cv2.blur(image.astype(np.float32), (5, 5))
    row, column = np.unravel_index(smooth.argmin(), smooth.shape)
    return bool(column > image.shape[1] / 2), bool(row < image.shape[0] / 2)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (8, [-3, -2, -1, 0, 1, 2, 3, 4]),
        (2, [-1, 0, 1]),
        (1, [0]),
        # With one mask per second, most views showed the floor or another animal.
        (20, [-3, -2, -1, 0, 1, 2, 3, 4]),
    ],
)
def test_the_views_stay_close_to_the_moment(cage, step, expected):
    recording = Recording(Masks(cage.masks), cage.video_path, IdentityConfig())
    recording.frame_step = step

    builder = CropBuilder(IdentityConfig(), recording, np.arange(len(recording)))

    assert builder._offsets == expected


@pytest.mark.parametrize(("most_views", "expected"), [(400, 3), (10, 2)])
def test_a_long_recording_has_fewer_views_of_each_picture(cage, most_views, expected):
    # An hour with eight animals needed 14 GB of memory.
    config = replace(IdentityConfig(), most_views=most_views)
    recording = Recording(Masks(cage.masks), cage.video_path, config)  # 120 pictures

    builder = CropBuilder(config, recording, np.arange(len(recording)))

    assert len(builder._offsets) == expected


@pytest.mark.parametrize("angle", [0, 40, 95, 170, 230, 300])
def test_a_mark_on_the_left_side_stays_on_the_left(tmp_path, angle):
    # A mirrored picture would show the mark on the right: that is another animal.
    pictures = _build(*_still_animal(tmp_path, angle))

    is_in_front, is_up = _mark_side(pictures.inside[0, SAME_VIEW])

    # Lying to the right, left is up. Lying to the left, front and left both swap.
    assert is_in_front == is_up


def test_a_mask_that_was_made_smaller_lies_on_the_animal(tmp_path):
    # It was half a mask pixel too far to the right and too low.
    outline, path = _still_animal(tmp_path, angle=0, zoom=4)
    recording = Recording(Masks(outline, FRAME_STEP), path, IdentityConfig())
    builder = CropBuilder(IdentityConfig(), recording, np.zeros(1, int))
    floor = 60

    animal = builder._cut_animal(next(recording.iter_frames()), 0, 0) != floor
    mask = builder._cut_mask(0)

    middles = [np.argwhere(image).mean(axis=0) for image in (animal, mask)]
    np.testing.assert_allclose(*middles, atol=1)


def test_the_surroundings_are_zero_in_the_pictures_without_background(cage):
    pictures = _build(cage.masks, cage.video_path)

    outside = np.repeat(pictures.coverage[:, None] == 0, 8, axis=1)

    assert (pictures.inside[outside] == 0).all()
    assert (pictures.with_background[outside] != 0).any()


def test_a_sharper_camera_gives_the_same_picture(tmp_path):
    normal = _build(*_still_animal(tmp_path, angle=20))
    sharper = _build(*_still_animal(tmp_path, angle=20, zoom=3))

    difference = normal.inside[0, SAME_VIEW] - sharper.inside[0, SAME_VIEW]

    assert np.abs(difference).mean() < 0.1


def test_a_running_animal_stays_in_the_middle_of_all_its_views(cage):
    pictures = _build(cage.masks, cage.video_path)
    is_running = np.flatnonzero(np.abs(pictures.body_motion) > 0.1)
    # The first moments have no earlier frames to look at.
    pictures = pictures.inside[is_running[is_running > 3]].astype(np.float32)

    same_moment = pictures[:, [SAME_VIEW]]

    assert np.abs(pictures - same_moment).mean(axis=(0, 2, 3)).max() < 0.1


def test_movement_is_measured_along_the_body(cage):
    pictures = _build(cage.masks, cage.video_path)

    # The animals run 0.6 mask pixels per frame and are 38 long, except at a turn.
    speed = np.median(np.abs(pictures.body_motion))
    assert speed == pytest.approx(0.6 * FRAME_STEP / 38, rel=0.1)


def test_heads_are_turned_to_the_right():
    images = np.zeros((2, 1, 4, 6), np.float16)
    images[:, 0, 0, 0] = 1  # a mark in the upper left corner
    pictures = AnimalPictures(
        with_background=images.copy(),
        inside=images.copy(),
        coverage=images[:, 0].copy(),
        body_motion=np.array([0.2, -0.3]),
        head_right=np.array([0.5, 0.5]),
    )

    pictures.turn_heads_right(np.array([0.9, 0.2]))

    assert pictures.inside[0, 0, 0, 0] == 1
    assert pictures.inside[1, 0, 3, 5] == 1  # turned by 180 degrees, not mirrored
    assert pictures.coverage[1, 3, 5] == 1
    np.testing.assert_allclose(pictures.head_right, [0.9, 0.8])
    np.testing.assert_allclose(pictures.body_motion, [0.2, 0.3])

"""Tests for poser.core.pose_estimation."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
import zarr

from poser.core.pose_estimation import PoseEstimator


@pytest.mark.parametrize("shape", [(70, 16, 24), (70, 16, 24, 3)])
def test_yolo_gets_every_page_of_a_tiff_stack(tmp_path, shape):
    # OpenCV opens a TIFF too, but stops after its first page.
    frames = np.random.default_rng(0).integers(0, 256, shape).astype(np.uint8)
    path = tmp_path / "stack.tif"
    colours = "rgb" if len(shape) == 4 else "minisblack"
    tifffile.imwrite(path, frames, photometric=colours)
    estimator = PoseEstimator()

    n_frames = estimator.input_load(path)

    given = np.stack(list(estimator.iter_frames()))
    assert n_frames == len(frames)
    # YOLO expects BGR.
    np.testing.assert_array_equal(given, frames[..., ::-1] if len(shape) == 4 else frames)


EIGHT_BIT = np.random.default_rng(0).integers(0, 256, (40, 8, 8)).astype(np.uint8)
EIGHT_BIT[:20] //= 4  # the first chunk is darker, and has to stay darker


@pytest.mark.parametrize(
    "stored",
    [
        EIGHT_BIT,
        EIGHT_BIT.astype(np.uint16) * 16,
        (EIGHT_BIT / 255).astype(np.float32),
        np.where(EIGHT_BIT == 0, np.nan, EIGHT_BIT / 255),
        np.where(EIGHT_BIT == 255, np.inf, EIGHT_BIT / 255),
    ],
    ids=["8-bit", "12-bit in uint16", "0 to 1", "0 to 1 with gaps", "infinite values"],
)
def test_yolo_gets_8_bit_frames_from_any_zarr(tmp_path, stored):
    path = tmp_path / "recording.zarr"
    zarr.save_array(str(path), stored, chunks=(20, 8, 8))
    estimator = PoseEstimator()
    estimator.input_load(path)

    given = np.stack(list(estimator.iter_frames()))

    assert given.dtype == np.uint8
    np.testing.assert_allclose(given.astype(int), EIGHT_BIT, atol=2)


def test_a_dark_8_bit_zarr_is_not_made_brighter(tmp_path):
    path = tmp_path / "dark.zarr"
    zarr.save_array(str(path), EIGHT_BIT // 4)
    estimator = PoseEstimator()
    estimator.input_load(path)

    np.testing.assert_array_equal(list(estimator.iter_frames()), EIGHT_BIT // 4)


def test_a_flash_outside_the_sampled_frames_stays_white(tmp_path):
    frames = np.full((64, 8, 8), 1000, dtype=np.uint16)
    frames[33] = 4000
    path = tmp_path / "flash.zarr"
    zarr.save_array(str(path), frames)
    estimator = PoseEstimator()
    estimator.input_load(path)

    given = np.stack(list(estimator.iter_frames()))

    assert given.min() == 255


def test_only_the_chosen_camera_sets_the_brightness(tmp_path):
    frames = np.full((20, 2, 8, 8, 3), 4000, dtype=np.uint16)
    frames[:, 1] = 500
    path = tmp_path / "two_cameras.zarr"
    zarr.save_array(str(path), frames)
    estimator = PoseEstimator()
    estimator.input_load(path, camera=1)

    given = np.stack(list(estimator.iter_frames()))

    assert given.shape == (20, 8, 8, 3)
    assert given.min() == 255

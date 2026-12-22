"""Tests for poser.core.pose_estimation."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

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

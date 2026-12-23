"""Tests for poser.core.pose_estimation."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
import zarr
from ultralytics.engine.results import Results

from poser.core.pose_estimation import PoseEstimator
from poser.core.schemas.pose_estimation import InferenceMode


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


class _Tracker:
    """Stands in for a YOLO model: gives scripted places and IDs, frame by frame."""

    def __init__(self, frames):
        self._frames = iter(frames)

    def track(self, frame, **options):
        places, ids = next(self._frames)
        points = np.array(places, dtype=np.float32).reshape(-1, 1, 2)
        boxes = np.zeros((len(points), 6), dtype=np.float32)
        if ids is not None:
            boxes = np.insert(boxes, 4, ids, axis=1)
        points = np.repeat(np.insert(points, 2, 0.9, axis=2), 3, axis=1)
        return [Results(frame, "", {0: "animal"}, boxes=boxes, keypoints=points)]

    def predict(self, batch, **options):
        return [self.track(frame)[0] for frame in batch]


def _estimate(monkeypatch, frames, max_individuals, mode=InferenceMode.TRACK):
    """Run frames, each its places and IDs, through the estimator; returns x per animal."""
    estimator = PoseEstimator()
    estimator._model = _Tracker(frames)
    pictures = [np.zeros((8, 8, 3), dtype=np.uint8)] * len(frames)
    monkeypatch.setattr(estimator, "iter_frames", lambda: iter(pictures))
    records = list(estimator.iter_keypoints(mode, max_individuals=max_individuals))
    coords = estimator.coords_from_keypoints(records)
    return {name: animal["x"][0].tolist() for name, animal in coords.items()}


def test_one_animal_stays_one_whatever_ids_the_tracker_gives(monkeypatch):
    frames = [([(1, 5)], None), ([(2, 5)], [1]), ([(3, 5)], None), ([(4, 5)], [7])]

    assert _estimate(monkeypatch, frames, max_individuals=1) == {"ind1": [1, 2, 3, 4]}


def test_detections_without_an_id_join_the_track_they_turn_into(monkeypatch):
    # The first two frames list the animals the other way round.
    frames = [
        ([(50, 5), (10, 5)], None),
        ([(51, 5), (11, 5)], None),
        ([(12, 5), (52, 5)], [1, 2]),
        ([(13, 5), (53, 5)], [1, 2]),
    ]

    x = _estimate(monkeypatch, frames, max_individuals=2)

    assert x == {"ind1": [50, 51, 52, 53], "ind2": [10, 11, 12, 13]}


def test_detections_that_turn_into_no_track_are_left_out(monkeypatch):
    frames = [
        ([(10, 5), (90, 5)], None),  # 90 is not seen again
        ([(11, 5)], [1]),
        ([], None),
        ([(70, 5)], None),  # nothing in the frame after it
        ([], None),
    ]

    [x] = _estimate(monkeypatch, frames, max_individuals=2).values()

    np.testing.assert_array_equal(x, [10, 11, np.nan, np.nan, np.nan])


def test_predict_mode_numbers_the_animals_of_every_frame(monkeypatch):
    frames = [([(10, 5), (50, 5)], None), ([(11, 5), (51, 5)], None)]

    x = _estimate(monkeypatch, frames, 2, InferenceMode.PREDICT)

    assert x == {"ind1": [10, 11], "ind2": [50, 51]}

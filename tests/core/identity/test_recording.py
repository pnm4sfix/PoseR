"""Tests for poser.core.identity.recording."""

from __future__ import annotations

import math
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import zarr

from poser.core.exceptions import IdentityError
from poser.core.identity.recording import Recording
from poser.core.schemas.identity import IdentityConfig, Masks

from ...conftest import (
    FRAME_STEP,
    HEIGHT,
    LENGTH,
    MOMENTS,
    SCALE,
    WIDTH,
    draw_animals,
)


@pytest.fixture
def recording(cage) -> Recording:
    return Recording(Masks(cage.masks), cage.video_path, IdentityConfig())


def test_every_outline_is_a_picture(recording):
    assert len(recording) == 3 * MOMENTS
    assert recording.moment.tolist() == np.repeat(np.arange(MOMENTS), 3).tolist()
    assert recording.pictures_at(2).tolist() == [6, 7, 8]


def test_the_masks_are_placed_on_the_video(recording):
    assert recording.frame_step == FRAME_STEP
    assert recording.pixel_scale == SCALE
    assert recording.body_length == pytest.approx(LENGTH * SCALE, rel=0.05)
    # The middle of mask pixel 19 lies between the video pixels 38 and 39.
    np.testing.assert_allclose(recording.center[0], [38.5, 34.5], atol=0.2)


def test_the_angle_follows_the_long_axis(cage):
    mask = np.zeros((MOMENTS, HEIGHT, WIDTH), np.uint8)
    cv2.ellipse(mask[0], (60, 50), (20, 8), 30, 0, 360, 7, -1)

    recording = Recording(Masks(mask), cage.video_path, IdentityConfig())

    assert recording.angle[0] % 180 == pytest.approx(30, abs=2)
    assert recording.length[0] == pytest.approx(40 * SCALE, rel=0.05)


def test_an_outline_of_one_pixel_has_no_direction(cage):
    masks = cage.masks.copy()
    masks[5] = 0
    masks[5, 10, 10] = 4

    recording = Recording(Masks(masks), cage.video_path, IdentityConfig())

    [dot] = recording.pictures_at(5)
    assert recording.angle[dot] == 0
    assert np.isfinite(recording.center).all()


def test_mask_images_that_follow_closely_are_skipped(cage):
    # Masks on every frame would make eight times as many pictures of the same scene.
    every_frame = np.repeat(cage.masks, FRAME_STEP, axis=0)

    recording = Recording(Masks(every_frame), cage.video_path, IdentityConfig())

    assert recording.frame_step == FRAME_STEP
    np.testing.assert_array_equal(recording.masks, cage.masks)


def test_the_steps_are_smaller_where_animals_would_run_too_far(tmp_path):
    # In a time-lapse, 0.4 seconds by the frame rate of the file can be minutes.
    images = np.stack([draw_animals(frame)[1] for frame in range(0, 160, 4)])
    path = tmp_path / "time_lapse.zarr"
    zarr.save_array(str(path), images)

    recording = Recording(Masks(images), path, IdentityConfig())

    assert recording.frame_step == 2  # 4 would be too far, although 8 are 0.4 seconds


def test_the_steps_follow_the_frame_rate_of_the_video(tmp_path):
    # At 60 frames a second, 0.4 seconds are 24 frames.
    path = tmp_path / "fast.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60, (20, 20))
    for _ in range(96):
        writer.write(np.zeros((20, 20, 3), np.uint8))
    writer.release()

    images = np.ones((96, 10, 10), np.uint8)
    recording = Recording(Masks(images), path, IdentityConfig())

    assert recording.frame_step == 24


def test_a_video_can_be_shorter_than_one_step(make_video):
    images = np.ones((8, 10, 10), np.uint8)

    recording = Recording(Masks(images), make_video(8), IdentityConfig())

    assert recording.moment_count == 2


def test_large_masks_are_made_smaller(cage):
    # Masks of a sharp camera would fill the memory: 7 GB for 12 minutes in full HD.
    large = cage.masks.repeat(SCALE, axis=1).repeat(SCALE, axis=2)

    recording = Recording(Masks(large), cage.video_path, IdentityConfig())

    np.testing.assert_array_equal(recording.masks, cage.masks)
    assert recording.masks.base is None  # which would keep the large ones
    assert recording.pixel_scale == SCALE


@pytest.fixture
def wide_video(tmp_path) -> Path:
    """Write 16 empty frames of a sharp camera, 2688 x 1520 pixels."""
    path, size = tmp_path / "wide.zarr", (1520, 2688)
    zarr.open_array(str(path), "w", shape=(16, *size), chunks=(1, *size), dtype="u1")
    return path


def test_masks_made_smaller_while_reading_lie_exactly_on_the_video(wide_video):
    # They were refused as another shape, or shifted by up to 9 pixels.
    images = np.zeros((16, 254, 448), np.uint8)
    images[:, 100:116, 200:240] = 1
    masks = Masks(images, full_size=(1520, 2688), pixel_step=6)

    recording = Recording(masks, wide_video, IdentityConfig())

    assert recording.pixel_scale == 6
    np.testing.assert_allclose(recording.center[0], [219.5 * 6, 107.5 * 6])


def test_a_person_can_make_the_masks_of_a_wide_video_smaller(wide_video):
    images = np.zeros((16, 254, 448), np.uint8)  # 253.3 rows are not possible
    images[:, 100:116, 200:240] = 1

    recording = Recording(Masks(images), wide_video, IdentityConfig())

    assert recording.pixel_scale == pytest.approx(6, rel=0.01)


def test_masks_of_another_video_are_refused(cage):
    with pytest.raises(IdentityError, match="320 frames and there are 39 mask images"):
        Recording(Masks(cage.masks[:-1]), cage.video_path, IdentityConfig())
    with pytest.raises(IdentityError, match="another shape"):
        # Two more rows, as if the masks were made from a larger copy of the video.
        larger = np.pad(cage.masks, ((0, 0), (0, 2), (0, 0)))
        Recording(Masks(larger), cage.video_path, IdentityConfig())
    with pytest.raises(IdentityError, match="no animal"):
        Recording(Masks(cage.masks * 0), cage.video_path, IdentityConfig())


@pytest.fixture
def make_video(tmp_path):
    """Write a black video with this many frames."""

    def write(frames: int) -> Path:
        path = tmp_path / f"{frames}.zarr"
        zarr.save_array(str(path), np.zeros((frames, 20, 20), np.uint8))
        return path

    return write


@pytest.mark.parametrize(("frames", "step"), [(901, 30), (320, 8), (321, 8), (241, 12)])
def test_the_last_stretch_of_a_video_can_be_shorter(make_video, frames, step):
    # Rounding frames / masks refused right masks, or placed them on wrong frames.
    images = np.ones((math.ceil(frames / step), 10, 10), np.uint8)

    recording = Recording(Masks(images), make_video(frames), IdentityConfig())

    assert recording.frame_step == step


@pytest.mark.parametrize("step", [1, 8])
def test_a_video_can_have_fewer_frames_than_its_file_promises(tmp_path, step):
    # The camera lost one frame, so by its times the video is one frame longer.
    path = tmp_path / "gap.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=20)
        stream.height, stream.width, stream.pix_fmt = 20, 20, "yuv420p"
        for number in range(160):
            frame = av.VideoFrame(20, 20, "yuv420p")
            frame.pts = number + (number >= 90)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    images = np.ones((160 // step, 10, 10), np.uint8)

    recording = Recording(Masks(images), path, IdentityConfig())

    assert (recording.frame_count, recording.frame_step) == (160, 8)


def test_a_step_that_nobody_can_know_is_not_guessed(make_video):
    # 32 images fit 1500 frames with a step of 47 and of 48.
    images, video = np.ones((32, 10, 10), np.uint8), make_video(1500)

    with pytest.raises(IdentityError, match="every 47 or every 48 frames"):
        Recording(Masks(images), video, IdentityConfig())

    recording = Recording(Masks(images, frame_step=48), video, IdentityConfig())
    assert recording.frame_step == 48


def test_painting_shows_the_value_of_each_picture(recording, cage):
    painted = recording.paint(np.arange(len(recording)) + 1)

    assert np.unique(painted[4]).tolist() == [0, 13, 14, 15]
    np.testing.assert_array_equal(painted[4] == 14, cage.masks[4] == 2)

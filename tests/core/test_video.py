"""Tests for poser.core.video."""

from __future__ import annotations

from fractions import Fraction

import av
import numpy as np
import pytest
import tifffile

from poser.core.video import CHUNK_FRAMES, read_video

HEIGHT = 32
WIDTH = 48
# Three chunks, the last one short, so reads cross two chunk boundaries.
N_FRAMES = 2 * CHUNK_FRAMES + 22


def _write_video(
    path, frames: np.ndarray, times=None, b_frames: int = 0, fps: int = 25
) -> None:
    """Encode (T, H, W, 3) RGB frames as MPEG-4, shown at times / fps seconds."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.codec_context.time_base = Fraction(1, fps)
        stream.codec_context.max_b_frames = b_frames
        for time, image in zip(times or range(len(frames)), frames):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = time, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _decode_front_to_back(path) -> np.ndarray:
    """Every frame as (T, H, W, 3), decoded in file order with no seeking."""
    with av.open(str(path)) as container:
        return np.stack(
            [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        )


def _brightness(n_frames: int) -> np.ndarray:
    """One level per frame, far enough apart that no two frames look alike."""
    return ((np.arange(n_frames) * 37) % 256).astype(np.uint8)


def test_colour_video_matches_a_front_to_back_decode(tmp_path):
    frames = np.empty((N_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    level = _brightness(N_FRAMES)[:, None, None]
    frames[..., 0] = level
    frames[..., 1] = 255 - level
    frames[..., 2] = 128
    path = tmp_path / "colour.avi"
    _write_video(path, frames)

    video = read_video(path)

    assert video.shape == (N_FRAMES, HEIGHT, WIDTH, 3)
    assert video.dtype == np.uint8
    # Each chunk seeks to a keyframe and decodes forward from there, so a
    # wrong seek shows up as frames out of place.
    np.testing.assert_array_equal(np.asarray(video), _decode_front_to_back(path))


def test_grey_video_has_no_channel_axis(tmp_path):
    level = _brightness(N_FRAMES)[:, None, None, None]
    frames = np.broadcast_to(level, (N_FRAMES, HEIGHT, WIDTH, 3))
    path = tmp_path / "grey.avi"
    _write_video(path, np.ascontiguousarray(frames))

    video = read_video(path)

    assert video.shape == (N_FRAMES, HEIGHT, WIDTH)
    np.testing.assert_array_equal(
        np.asarray(video), _decode_front_to_back(path)[..., 0]
    )


def _grey_frames() -> np.ndarray:
    level = _brightness(N_FRAMES)[:, None, None, None]
    return np.broadcast_to(level, (N_FRAMES, HEIGHT, WIDTH, 3)).copy()


@pytest.mark.parametrize(
    "times",
    [
        [i + 25 for i in range(N_FRAMES)],
        [i + 25 * (i >= 80) for i in range(N_FRAMES)],
        [i + i // 30 for i in range(N_FRAMES)],
    ],
    ids=["clock starts at 1 s", "camera paused for 1 s", "single frames dropped"],
)
def test_frames_are_numbered_by_their_place_in_the_file(tmp_path, times):
    path = tmp_path / "grey.mp4"
    _write_video(path, _grey_frames(), times)

    video = np.asarray(read_video(path))

    np.testing.assert_array_equal(video, _decode_front_to_back(path)[..., 0])


def test_a_chunk_that_starts_between_b_frames_is_read_from_its_keyframe(tmp_path):
    # A seek in an .avi goes by decoding order, so asking for the time of a
    # B-frame can land on the keyframe that is shown after it.
    path = tmp_path / "b_frames.avi"
    _write_video(path, _grey_frames(), b_frames=2)

    video = np.asarray(read_video(path))

    np.testing.assert_array_equal(video, _decode_front_to_back(path)[..., 0])


@pytest.mark.parametrize("fps", [25, 2000])  # at 2000, two frames share each time
def test_an_mkv_is_opened_although_it_does_not_say_how_many_frames_it_holds(
    tmp_path, fps
):
    path = tmp_path / "grey.mkv"
    _write_video(path, _grey_frames(), fps=fps)

    video = np.asarray(read_video(path))

    np.testing.assert_array_equal(video, _decode_front_to_back(path)[..., 0])


@pytest.mark.parametrize("shape", [(150, 16, 24), (150, 16, 24, 3), (1, 16, 24)])
@pytest.mark.parametrize("one_page_at_a_time", [False, True])
def test_a_tiff_stack_is_read_as_a_video(tmp_path, shape, one_page_at_a_time):
    frames = np.random.default_rng(0).integers(0, 4096, shape).astype(np.uint16)
    colours = "rgb" if len(shape) == 4 else "minisblack"
    path = tmp_path / "stack.TIF"
    with tifffile.TiffWriter(path) as tif:
        for part in frames if one_page_at_a_time else [frames]:
            tif.write(part, photometric=colours, contiguous=False)

    video = read_video(path)

    assert video.numblocks[0] == -(-len(frames) // CHUNK_FRAMES)
    np.testing.assert_array_equal(np.asarray(video), frames)


def test_a_tiff_with_two_channels_is_refused(tmp_path):
    path = tmp_path / "channels.tif"
    stack = np.zeros((10, 2, 16, 24), dtype=np.uint8)
    tifffile.imwrite(path, stack, imagej=True, metadata={"axes": "TCYX"})

    with pytest.raises(ValueError, match="one grey or RGB picture per frame"):
        read_video(path)


def test_a_tiff_compressed_in_an_unknown_way_is_refused(tmp_path):
    path = tmp_path / "compressed.tif"
    tifffile.imwrite(path, np.zeros((10, 16, 24), dtype=np.uint8))
    with tifffile.TiffFile(path, mode="r+b") as tif:
        tif.pages[0].tags["Compression"].overwrite(32908)  # nothing reads this one

    with pytest.raises(ValueError, match="or as a TIFF without compression"):
        read_video(path)

"""Read a video file as a lazy array that decodes frames only when indexed."""

from __future__ import annotations

from pathlib import Path

import av
import dask
import dask.array as da
import imageio.v3 as iio
import numpy as np

CHUNK_FRAMES = 64


def read_video(path: str | Path) -> da.Array:
    """Open a video without decoding it.

    Frames are decoded in chunks of CHUNK_FRAMES when the array is indexed, so
    only the chunks being looked at are ever in memory.

    Returns:
        (T, H, W, 3) RGB frames, or (T, H, W) when the first frame is grey.

    Raises:
        OSError: If the file does not report how many frames it holds.
    """
    path = str(path)
    props = iio.improps(path, plugin="pyav")
    n_frames = props.n_images
    if not n_frames:
        raise OSError("Could not read video metadata")
    frame_times = _frame_times(path)
    n_frames = len(frame_times)
    # props.shape is (H, W, C) or (N, H, W, C), so count from the end.
    height, width = int(props.shape[-3]), int(props.shape[-2])

    first = iio.imread(path, index=0, plugin="pyav")
    grey = (
        first.ndim == 3
        and first.shape[2] == 3
        and np.array_equal(first[:, :, 0], first[:, :, 1])
    )

    chunks = []
    for start in range(0, n_frames, CHUNK_FRAMES):
        count = min(CHUNK_FRAMES, n_frames - start)
        shape = (count, height, width) if grey else (count, height, width, 3)
        chunk = dask.delayed(_read_chunk)(
            path, frame_times[start], count, height, width, grey, props.dtype
        )
        chunks.append(da.from_delayed(chunk, shape=shape, dtype=props.dtype))
    return da.concatenate(chunks, axis=0)


def _frame_times(path: str) -> list[tuple[int, int]]:
    """Read when each frame is shown and where to seek for it, without decoding.

    Returns:
        One pair of timestamps per frame, in the order the frames are shown:
        its own, and the one a seek needs to reach the keyframe before it.
    """
    with av.open(path) as container:
        # Files store frames in decoding order (dts), which can differ from the
        # order they are shown in (pts). Seeking goes by the decoding order.
        packets = sorted(
            (
                packet.pts,
                packet.pts if packet.dts is None else packet.dts,
                packet.is_keyframe,
                packet.is_discard,
            )
            for packet in container.demux(video=0)
            if packet.pts is not None
        )
    times = []
    for shown_time, decoded_time, is_keyframe, is_discard in packets:
        if is_keyframe or not times:
            seek_time = decoded_time
        # A trimmed file marks the frames that no player shows.
        if not is_discard:
            times.append((shown_time, seek_time))
    return times


def _read_chunk(
    path: str,
    first_frame: tuple[int, int],
    count: int,
    height: int,
    width: int,
    grey: bool,
    dtype: np.dtype,
) -> np.ndarray:
    """Decode count frames from first_frame on, a pair from _frame_times."""
    first_time, seek_time = first_frame
    shape = (count, height, width) if grey else (count, height, width, 3)
    out = np.empty(shape, dtype=dtype)
    written = 0
    with av.open(path) as container:
        stream = container.streams.video[0]
        container.seek(seek_time, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is not None and frame.pts < first_time:
                continue
            if written >= count:
                break
            image = frame.to_ndarray(format="rgb24")
            out[written] = image[:, :, 0] if grey else image
            written += 1
    # A file that ends early leaves the rest of the chunk unwritten.
    return out

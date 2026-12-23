"""Read a video file as a lazy array that decodes frames only when indexed."""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

import av
import dask
import dask.array as da
import imageio.v3 as iio
import numpy as np
import tifffile

CHUNK_FRAMES = 64
TIFF_SUFFIXES = (".tif", ".tiff")


def read_video(path: str | Path) -> da.Array:
    """Open a video or a TIFF stack without decoding it.

    Frames are decoded in chunks of CHUNK_FRAMES when the array is indexed, so
    only the chunks being looked at are ever in memory.

    Returns:
        (T, H, W, 3) RGB frames, or (T, H, W) when the first frame is grey.

    Raises:
        OSError: If no frames are found in the file.
        ValueError: If a TIFF does not hold one grey or RGB picture per frame,
            or its compression cannot be read.
    """
    path = str(path)
    if Path(path).suffix.lower() in TIFF_SUFFIXES:
        return _read_tiff(path)
    props = iio.improps(path, plugin="pyav")
    frame_times = _frame_times(path)
    n_frames = len(frame_times)
    if not n_frames:
        raise OSError(
            f"No frames found in {Path(path).name}. Save it as an MP4 or AVI video "
            "and open that."
        )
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
        # MKV rounds times to milliseconds, so frames of a fast video can share
        # one. Read from the first frame with that time and cut off the extra ones.
        first = bisect_left(frame_times, frame_times[start][:1])
        extra = start - first
        chunk = dask.delayed(_read_chunk)(
            path, frame_times[first], extra + count, height, width, grey, props.dtype
        )[extra:]
        chunks.append(da.from_delayed(chunk, shape=shape, dtype=props.dtype))
    return da.concatenate(chunks, axis=0)


def _read_tiff(path: str) -> da.Array:
    """Open a TIFF stack as (T, H, W) or (T, H, W, 3) frames, one page each."""
    with tifffile.TiffFile(path) as tif:
        n_frames, page, stack = len(tif.pages), tif.pages[0], tif.series[0]
        is_picture = page.axes == "YX" or (page.axes == "YXS" and page.shape[2] == 3)
        # A file written page by page is described as many stacks of one page.
        if not is_picture or stack.shape not in (page.shape, (n_frames, *page.shape)):
            raise ValueError(
                f"PoseR cannot read {Path(path).name} frame by frame: it holds "
                f"{stack.axes} data of shape {stack.shape}. Save it as an AVI or MP4 "
                "video, or as a TIFF with one grey or RGB picture per frame."
            )
        frame_shape, dtype = page.shape, page.dtype
        try:
            page.asarray()
        except ValueError as exc:
            raise ValueError(
                f"PoseR cannot decompress {Path(path).name}. Save it as an AVI or MP4 "
                "video, or as a TIFF without compression."
            ) from exc

    chunks = []
    for start in range(0, n_frames, CHUNK_FRAMES):
        shape = (min(CHUNK_FRAMES, n_frames - start), *frame_shape)
        chunk = dask.delayed(_read_tiff_chunk)(path, start, shape)
        chunks.append(da.from_delayed(chunk, shape=shape, dtype=dtype))
    return da.concatenate(chunks, axis=0)


def _read_tiff_chunk(path: str, start: int, shape: tuple[int, ...]) -> np.ndarray:
    """Read shape[0] pages from start; one page comes without a frame axis."""
    return tifffile.imread(path, key=slice(start, start + shape[0])).reshape(shape)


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
        # A seek to a time that two frames share can miss the keyframe if it is
        # the second of them.
        if not times or (is_keyframe and shown_time != times[-1][0]):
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

"""The outlines of all visible animals in one video."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..exceptions import IdentityError
from ..pose_estimation import PoseEstimator
from ..schemas.identity import IdentityConfig, Masks

log = logging.getLogger(__name__)

# Mask pixels along a body. The method was tested with this many, and more of them only
# take time and memory.
_ENOUGH_PIXELS = 38
_USUAL_FRAME_RATE = 20  # for a TIFF stack or a zarr array, which do not hold one
_LOST_FRAMES = 2  # some video files promise a frame or two more than they hold


def find_shrink(masks: Sequence[np.ndarray]) -> int:
    """Work out how much smaller mask images can be and still show the bodies well."""
    sample = masks[:: max(1, len(masks) // 50)]
    sizes = np.concatenate([np.bincount(mask.ravel())[1:] for mask in sample])
    if not sizes.any():  # the sample shows no animal
        return 1
    # An animal is a bit more than twice as long as it is wide.
    length = 1.7 * np.sqrt(np.median(sizes[sizes > 0]))
    return max(1, int(length // _ENOUGH_PIXELS))


@dataclass(frozen=True, slots=True)
class Overlap:
    """How much B outlines of one mask image and A of a later one cover each other.

    Shares from 0 to 1, each (B, A), in the order of the numbers of the outlines.
    """

    of_before: np.ndarray  # share of the outline before
    of_after: np.ndarray  # share of the outline after
    of_both: np.ndarray  # share of both together


def measure_overlap(before: np.ndarray, after: np.ndarray) -> Overlap:
    """Compare every outline of a mask image with every one of a later image."""
    before, after = _renumber(before), _renumber(after)
    shape = before.max() + 1, after.max() + 1  # with the background as the first
    place = np.ravel_multi_index((before.ravel(), after.ravel()), shape)
    table = np.bincount(place, minlength=shape[0] * shape[1]).reshape(shape)
    size_before = table[1:].sum(axis=1)[:, None]
    size_after = table[:, 1:].sum(axis=0)
    shared = table[1:, 1:]
    both = size_before + size_after - shared
    return Overlap(shared / size_before, shared / size_after, shared / both)


def _renumber(image: np.ndarray) -> np.ndarray:
    """Give the outlines in a mask image the numbers 1, 2, 3 and so on."""
    is_used = np.bincount(image.ravel()) > 0
    is_used[0] = True  # the background keeps the 0
    return (np.cumsum(is_used) - 1)[image]


class Recording:
    """The outlines of all visible animals in one video, without their names.

    A moment is a video frame that has a mask image. A picture is one animal in one
    moment. P pictures are sorted by moment. Lengths and places are in video pixels.

    Args:
        config: How far apart the mask images in use may be.

    Attributes:
        masks: The mask images in use. Large ones are made smaller.
        moment: Moment of each picture, (P,).
        center: Middle of each outline as x, y, (P, 2).
        angle: Direction of the long body axis in degrees, (P,).
        length, body_length: Body length of each picture, (P,), and the usual one.
        frame_step: Video frames from one moment to the next.
        frame_rate: Video frames per second, if the file tells the truth.
        pixel_scale, pixel_offset: Size of a mask pixel, and the middle of the first.

    Raises:
        IdentityError: If there are no outlines, or the masks do not fit the video.
    """

    def __init__(
        self, masks: Masks, video_path: str | Path, config: IdentityConfig
    ) -> None:
        self._video = PoseEstimator()
        self.frame_count = self._video.input_load(video_path)
        self.frame_rate = self._video.frame_rate or _USUAL_FRAME_RATE
        self.frame_step = masks.frame_step or self._find_frame_step(len(masks.images))
        self._check_count(len(masks.images))
        self.pixel_scale = self._find_pixel_scale(masks)
        self.pixel_offset = (self.pixel_scale - 1) / 2
        shrink = find_shrink(masks.images)
        images = masks.images[:, ::shrink, ::shrink]
        self.pixel_scale *= masks.pixel_step * shrink
        skip = self._find_skip(images, config)
        self.masks = images[::skip].copy()  # so that nothing holds the large ones
        self.frame_step *= skip

        numbers = [np.flatnonzero(np.bincount(m.ravel())[1:]) + 1 for m in self.masks]
        self.moment = np.repeat(np.arange(len(self.masks)), [len(n) for n in numbers])
        if len(self.moment) == 0:
            raise IdentityError(
                "The masks are empty: they show no animal in any frame."
            )
        self._number = np.concatenate(numbers)
        self.center = np.zeros((len(self), 2))
        self.angle = np.zeros(len(self))
        self.length = np.zeros(len(self))
        for picture in range(len(self)):
            self._measure(picture)
        self.body_length = float(np.median(self.length))
        log.info(
            "%s: %d outlines in %d moments, one every %d frames; body length %.0f px",
            Path(video_path).name,
            len(self),
            len(self.masks),
            self.frame_step,
            self.body_length,
        )

    def __len__(self) -> int:
        return len(self.moment)

    @property
    def moment_count(self) -> int:
        """Number of moments from the start to the end of the video."""
        return len(self.masks)

    def pictures_at(self, moment: int) -> np.ndarray:
        """List the pictures that belong to one moment."""
        return np.arange(*np.searchsorted(self.moment, [moment, moment + 1]))

    def picture_at(self, frame: float, x: float, y: float) -> int | None:
        """Find the animal at a place in the video, or None.

        Between two mask images the nearer one counts, as in the viewer.
        """
        scale = np.array([self.frame_step, self.pixel_scale, self.pixel_scale])
        place = np.array([frame, y - self.pixel_offset, x - self.pixel_offset]) / scale
        place = np.round(place).astype(int)
        if (place < 0).any() or (place >= self.masks.shape).any():
            return None
        for picture in self.pictures_at(place[0]).tolist():
            if self.masks[tuple(place)] == self._number[picture]:
                return picture
        return None

    def outline(self, picture: int) -> np.ndarray:
        """Return the mask of one animal in one moment, (H, W)."""
        return self.masks[self.moment[picture]] == self._number[picture]

    def paint(self, values: np.ndarray) -> np.ndarray:
        """Fill every outline with the value of its picture, as (moments, H, W)."""
        painted = np.zeros(self.masks.shape, np.uint16)
        for moment, mask in enumerate(self.masks):
            pictures = self.pictures_at(moment)
            value_of_number = np.zeros(int(mask.max()) + 1, np.uint16)
            value_of_number[self._number[pictures]] = values[pictures]
            painted[moment] = value_of_number[mask]
        return painted

    def place_body_points(self, head_right: np.ndarray) -> np.ndarray:
        """Place the head, centre and tail on the long axis of each outline.

        Args:
            head_right: Chance that the head is at the right end of the axis, (P,).

        Returns:
            x and y in video pixels, (P, 3, 2).
        """
        angle = np.radians(np.where(head_right < 0.5, self.angle + 180, self.angle))
        towards_head = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        half_body = towards_head * self.length[:, None] / 2
        points = [self.center + half_body, self.center, self.center - half_body]
        return np.stack(points, axis=1)

    def iter_frames(self) -> Iterator[np.ndarray]:
        """Yield every video frame in grey, (height, width)."""
        for frame in self._video.iter_frames():
            if frame.ndim == 3 and frame.shape[2] == 3:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                yield frame.reshape(frame.shape[:2])

    def _find_frame_step(self, count: int) -> int:
        """Work out how many video frames lie between two mask images."""
        for frames in range(self.frame_count, self.frame_count - _LOST_FRAMES - 1, -1):
            # The last stretch of a video is usually shorter than the others.
            step = max(1, math.ceil(frames / count))
            if math.ceil(frames / step) == count:
                break
        if math.ceil(frames / (step + 1)) == count:
            raise IdentityError(
                f"{count} mask images are too few for {self.frame_count:,} frames: "
                f"there can be one every {step} or every {step + 1} frames. Choose "
                "all mask images of the video at once, or use a longer video."
            )
        return step

    def _find_skip(self, images: np.ndarray, config: IdentityConfig) -> int:
        """Work out how many mask images to go on at a time.

        Images that follow closely show nearly the same. But the frame rate of a file
        can be wrong, as in a time-lapse, and some animals are fast. So the steps get
        smaller until the typical outline still lies on itself.
        """
        skip = int(config.seconds_per_moment * self.frame_rate / self.frame_step)
        while skip > 1:
            best = []
            for i in range(0, len(images) - skip, max(1, len(images) // 100)):
                overlap = measure_overlap(images[i], images[i + skip]).of_both
                best.extend(overlap.max(axis=1, initial=0))
            if best and np.median(best) >= config.smallest_overlap:
                return skip
            skip //= 2
        return 1

    def _check_count(self, count: int) -> None:
        """Refuse masks that cannot belong to this video."""
        last = self.frame_count - _LOST_FRAMES
        possible = range(last, self.frame_count + 1)
        if count not in [math.ceil(frames / self.frame_step) for frames in possible]:
            raise IdentityError(
                f"The video has {self.frame_count:,} frames and there are "
                f"{count:,} mask images, which do not fit together. Pick the "
                "masks that were made from this video."
            )

    def _find_pixel_scale(self, masks: Masks) -> float:
        """Work out how many video pixels one pixel of the full masks covers."""
        height, width = next(self._video.iter_frames()).shape[:2]
        mask_height, mask_width = masks.full_size or masks.images.shape[1:]
        scale = height / mask_height
        # Both sides of the masks were rounded to whole pixels, and in a wide video a
        # rounded height makes the width wrong by even more.
        if abs(width / scale - mask_width) > max(1, width / height):
            raise IdentityError(
                f"The video is {width} x {height} pixels and the mask images are "
                f"{mask_width} x {mask_height}, which is another shape. Pick the masks "
                "that were made from this video."
            )
        return scale

    def _measure(self, picture: int) -> None:
        """Find the middle, direction and length of one outline."""
        rows, columns = np.nonzero(self.outline(picture))
        points = np.stack([columns, rows], axis=1) * self.pixel_scale
        points += self.pixel_offset
        self.center[picture] = points.mean(axis=0)
        if len(points) <= 3:  # only a dot, too small to have a direction
            return
        spread, axes = np.linalg.eigh(np.cov((points - self.center[picture]).T))
        self.angle[picture] = np.degrees(np.arctan2(axes[1, -1], axes[0, -1]))
        self.length[picture] = 4 * np.sqrt(spread[-1])  # exact for an ellipse

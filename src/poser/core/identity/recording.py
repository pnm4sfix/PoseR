"""The outlines of all visible animals in one video."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..exceptions import IdentityError
from ..pose_estimation import PoseEstimator
from ..schemas.identity import Masks

log = logging.getLogger(__name__)

# Mask pixels along a body. The method was tested with this many, and more of them only
# take time and memory.
_ENOUGH_PIXELS = 38


class Recording:
    """The outlines of all visible animals in one video, without their names.

    A moment is a video frame that has a mask image. A picture is one animal in one
    moment. P pictures are sorted by moment. Lengths and places are in video pixels.

    Args:
        frames_per_moment: At most so many video frames between two mask images in use.

    Attributes:
        masks: The mask images in use. Large ones are made smaller.
        moment: Moment of each picture, (P,).
        center: Middle of each outline as x, y, (P, 2).
        angle: Direction of the long body axis in degrees, (P,).
        length, body_length: Body length of each picture, (P,), and the usual one.
        frame_step: Video frames from one moment to the next.
        pixel_scale, pixel_offset: Size of a mask pixel, and the middle of the first.

    Raises:
        IdentityError: If there are no outlines, or the masks do not fit the video.
    """

    def __init__(
        self, masks: Masks, video_path: str | Path, frames_per_moment: int
    ) -> None:
        self._video = PoseEstimator()
        self.frame_count = self._video.input_load(video_path)
        self.frame_step = masks.frame_step or self._find_frame_step(len(masks.images))
        self._check_masks(masks.images)
        self.pixel_scale = self._find_pixel_scale(masks.images)
        self.pixel_offset = (self.pixel_scale - 1) / 2
        skip = max(1, frames_per_moment // self.frame_step)
        shrink = self._find_shrink(masks.images)
        self.masks = masks.images[::skip, ::shrink, ::shrink]
        self.frame_step *= skip
        self.pixel_scale *= shrink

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

    def compare_outlines(self, moment: int) -> tuple[np.ndarray, ...]:
        """Compare the outlines of a moment with those of the moment before.

        Returns:
            The mask pixels that they share, (B, A) for B pictures before and A after,
            and the size of each outline before, (B,), and after, (A,).
        """
        rows, columns = len(self.pictures_at(moment - 1)), len(self.pictures_at(moment))
        before = self._paint_moment(moment - 1, np.arange(rows) + 1)
        after = self._paint_moment(moment, np.arange(columns) + 1)
        shape = rows + 1, columns + 1  # with the background as the first of both
        place = np.ravel_multi_index((before.ravel(), after.ravel()), shape)
        shared = np.bincount(place, minlength=shape[0] * shape[1]).reshape(shape)
        return shared[1:, 1:], shared[1:].sum(axis=1), shared[:, 1:].sum(axis=0)

    def paint(self, values: np.ndarray) -> np.ndarray:
        """Fill every outline with the value of its picture, as (moments, H, W)."""
        painted = np.zeros(self.masks.shape, np.uint16)
        for moment in range(self.moment_count):
            pictures = self.pictures_at(moment)
            painted[moment] = self._paint_moment(moment, values[pictures])
        return painted

    def _paint_moment(self, moment: int, values: np.ndarray) -> np.ndarray:
        """Fill the outlines of one moment with the values of its pictures, (H, W)."""
        mask = self.masks[moment]
        value_of_number = np.zeros(int(mask.max()) + 1, int)
        value_of_number[self._number[self.pictures_at(moment)]] = values
        return value_of_number[mask]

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
        # The last stretch of a video is usually shorter than the others.
        step = math.ceil(self.frame_count / count)
        if math.ceil(self.frame_count / (step + 1)) == count:
            raise IdentityError(
                f"There are only {count} mask images, too few to tell if there is one "
                f"every {step} or every {step + 1} frames. Use a longer video."
            )
        return step

    def _check_masks(self, images: np.ndarray) -> None:
        """Refuse masks that cannot belong to this video."""
        if math.ceil(self.frame_count / self.frame_step) != len(images):
            raise IdentityError(
                f"The video has {self.frame_count:,} frames and there are "
                f"{len(images):,} mask images, which do not fit together. Pick the "
                "masks that were made from this video."
            )

    def _find_pixel_scale(self, images: np.ndarray) -> float:
        """Work out how many video pixels one mask pixel covers."""
        height, width = next(self._video.iter_frames()).shape[:2]
        mask_height, mask_width = images.shape[1:]
        scale = height / mask_height
        # The size of the masks was rounded to whole pixels.
        if abs(width / scale - mask_width) > 1:
            raise IdentityError(
                f"The video is {width} x {height} pixels and the mask images are "
                f"{mask_width} x {mask_height}, which is another shape. Pick the masks "
                "that were made from this video."
            )
        return scale

    @staticmethod
    def _find_shrink(masks: np.ndarray) -> int:
        """Work out how much smaller the masks can be and still show the bodies well."""
        sample = masks[:: max(1, len(masks) // 50)]
        sizes = np.concatenate([np.bincount(mask.ravel())[1:] for mask in sample])
        if not sizes.any():  # the sample shows no animal
            return 1
        # An animal is a bit more than twice as long as it is wide.
        length = 1.7 * np.sqrt(np.median(sizes[sizes > 0]))
        return max(1, int(length // _ENOUGH_PIXELS))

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

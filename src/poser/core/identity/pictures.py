"""Cut every animal out of the video, with its body lying flat."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from poser.models.identity_nets import PICTURE_HEIGHT, PICTURE_WIDTH

from ..schemas.identity import IdentityConfig
from .recording import Recording

# Dots in a picture that one body length covers, so that the camera does not matter.
_BODY_LENGTH_IN_DOTS = 38


@dataclass(slots=True)
class AnimalPictures:
    """The cut-out pictures of all animals.

    P is the number of pictures and S of views: video frames around the moment that
    show the same animal. Brightness is relative: 0 is the average of its own fur.

    Attributes:
        with_background: Pictures including the surroundings, (P, S, H, W).
        inside: The same pictures, 0 outside the animal, (P, S, H, W).
        coverage: How much of each dot is animal, 0 to 1, (P, H, W).
        body_motion: Movement along the body in body lengths per moment, (P,).
            Positive means towards the right side of the picture.
        head_right: Chance that the head is on the right side, (P,). 0.5 as long as
            nobody has looked for the heads.
    """

    with_background: np.ndarray
    inside: np.ndarray
    coverage: np.ndarray
    body_motion: np.ndarray
    head_right: np.ndarray

    @property
    def view_count(self) -> int:
        """Number of views of each picture."""
        return self.inside.shape[1]

    def turn_heads_right(self, head_right: np.ndarray) -> None:
        """Turn pictures by 180 degrees if their head is probably on the left.

        Args:
            head_right: Chance that the head is on the right side now, (P,).
        """
        turn = head_right < 0.5
        for images in (self.with_background, self.inside, self.coverage):
            images[turn] = images[turn][..., ::-1, ::-1]
        self.body_motion[turn] *= -1
        self.head_right = np.maximum(head_right, 1 - head_right)


class CropBuilder:
    """Cuts every animal out of the video and makes the pictures comparable.

    Args:
        motion_piece: Strict piece numbers, used only to measure movement, (P,).
    """

    def __init__(
        self, config: IdentityConfig, recording: Recording, motion_piece: np.ndarray
    ) -> None:
        self._recording = recording
        self._velocity = self._measure_velocity(motion_piece)
        # The views are spread evenly around the moment. They stay close to it, because
        # the outline is only right there. A long recording has fewer of each picture,
        # but at least two to compare.
        count = config.most_views // len(recording)
        shares = np.linspace(0, 1, np.clip(count, 2, config.views_per_picture) + 1)[1:]
        usual_step = config.seconds_per_moment * recording.frame_rate
        offsets = np.round((shares - 0.5) * min(recording.frame_step, usual_step))
        self._offsets = np.unique(offsets.astype(int)).tolist()
        dot = recording.body_length / _BODY_LENGTH_IN_DOTS
        self._size = round(PICTURE_WIDTH * dot), round(PICTURE_HEIGHT * dot)

    def build(self) -> AnimalPictures:
        """Read the video once and cut out every animal in every view."""
        views = self._offsets
        size = (PICTURE_HEIGHT, PICTURE_WIDTH)
        shape = (len(self._recording), len(views), *size)
        with_background = np.zeros(shape, np.float16)
        inside = np.zeros(shape, np.float16)
        coverage = np.zeros((len(self._recording), *size), np.float16)

        wanted = self._list_wanted_frames()
        masks = {}  # only of the animals in the frames around this one
        for frame_number, frame in enumerate(self._recording.iter_frames()):
            for picture, view in wanted[frame_number]:
                if picture not in masks:
                    masks[picture] = self._cut_mask(picture)
                    coverage[picture] = self._shrink(masks[picture])
                mask = masks[picture]
                crop = self._cut_animal(frame, picture, views[view])
                brightness = self._compare_to_fur(crop, mask)
                with_background[picture, view] = self._shrink(brightness)
                inside[picture, view] = self._shrink(np.where(mask, brightness, 0))
                if view == len(views) - 1:
                    del masks[picture]
        nobody_knows = np.full(len(self._recording), 0.5)
        return AnimalPictures(
            with_background, inside, coverage, self._measure_body_motion(), nobody_knows
        )

    def _measure_velocity(self, motion_piece: np.ndarray) -> np.ndarray:
        """Measure movement per moment, in video pixels, from the pieces."""
        center, moment = self._recording.center, self._recording.moment
        velocity = np.zeros_like(center)
        for number in np.unique(motion_piece):
            members = np.flatnonzero(motion_piece == number)
            before = members[np.maximum(np.arange(len(members)) - 1, 0)]
            after = members[np.minimum(np.arange(len(members)) + 1, len(members) - 1)]
            duration = np.maximum(moment[after] - moment[before], 1)
            velocity[members] = (center[after] - center[before]) / duration[:, None]
        return velocity

    def _measure_body_motion(self) -> np.ndarray:
        """Keep only the part of the movement that goes along the body."""
        angle = np.radians(self._recording.angle)
        body_axis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        return (self._velocity * body_axis).sum(axis=1) / self._recording.body_length

    def _list_wanted_frames(self) -> dict[int, list[tuple[int, int]]]:
        """List, for each video frame, the pictures and views to cut from it."""
        wanted = defaultdict(list)
        for picture, moment in enumerate(self._recording.moment.tolist()):
            for view, offset in enumerate(self._offsets):
                frame = moment * self._recording.frame_step + offset
                wanted[frame].append((picture, view))
        return wanted

    def _cut_animal(self, frame: np.ndarray, picture: int, offset: int) -> np.ndarray:
        """Cut an animal out of a frame that is offset frames from its moment."""
        moved = self._velocity[picture] * offset / self._recording.frame_step
        center = self._recording.center[picture] + moved
        return self._turn_and_cut(frame, picture, center, cv2.INTER_LINEAR)

    def _cut_mask(self, picture: int) -> np.ndarray:
        """Cut out the outline in the same way as the animal."""
        outline = self._recording.outline(picture).astype(np.uint8)
        scale, nearest = self._recording.pixel_scale, cv2.INTER_NEAREST
        large = cv2.resize(outline, None, fx=scale, fy=scale, interpolation=nearest)
        # Enlarged, a mask pixel fills a square. Its middle lies a bit to the right of
        # and below the place in the video that the pixel stands for.
        shift = (scale - 1) / 2 - self._recording.pixel_offset
        center = self._recording.center[picture] + shift
        return self._turn_and_cut(large, picture, center, nearest) > 0

    def _turn_and_cut(
        self, image: np.ndarray, picture: int, center: np.ndarray, method: int
    ) -> np.ndarray:
        """Turn an image so that the body lies flat, and cut a rectangle around it."""
        (width, height), (x, y) = self._size, center
        turn = cv2.getRotationMatrix2D((x, y), self._recording.angle[picture], 1.0)
        turn[:, 2] += width / 2 - x, height / 2 - y
        return cv2.warpAffine(image, turn, (width, height), flags=method)

    @staticmethod
    def _compare_to_fur(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Express brightness as the distance from the average of the fur."""
        crop = crop.astype(np.float32)
        # An outline of a few pixels says nothing about the fur.
        fur = crop[mask] if mask.sum() >= 20 else crop
        return np.clip((crop - fur.mean()) / (fur.std() + 1.0), -6, 6)

    @staticmethod
    def _shrink(image: np.ndarray) -> np.ndarray:
        """Shrink a cut-out from video pixels to the dots of a picture."""
        size, area = (PICTURE_WIDTH, PICTURE_HEIGHT), cv2.INTER_AREA
        return cv2.resize(image.astype(np.float32), size, interpolation=area)


def to_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """Move pictures (B, H, W) to the device, as (B, 1, H, W)."""
    return torch.from_numpy(images[:, None].astype(np.float32)).to(device)

"""Follow animals from moment to moment, and stop when in doubt."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..schemas.identity import IdentityConfig
from .recording import Recording, compare_outlines

_IMPOSSIBLE = 1e6


class PieceTracker:
    """Cuts a recording into pieces, each following one animal without doubt.

    An outline that clearly lies where it was a moment before is always the same animal.
    Otherwise a piece ends when the animal touches another one, when two outlines are
    almost equally close, or when no outline is close enough. Many short, clean pieces
    are better than a few long ones with two animals mixed up.
    """

    def __init__(self, config: IdentityConfig, recording: Recording) -> None:
        self._config = config
        self._recording = recording
        self._place = recording.center / recording.body_length

    def track(self, doubt_ratio: float, stop_when_touching: bool = True) -> np.ndarray:
        """Split all pictures into pieces.

        Args:
            doubt_ratio: Stop if the second-best match is less than this many times
                further away than the best one.

        Returns:
            The piece number of each picture, (P,).
        """
        recording = self._recording
        touching = np.zeros(len(recording), bool)
        if stop_when_touching:
            touching = self._find_touching()
        piece = np.full(len(recording), -1)
        next_piece = 0
        previous = np.array([], int)
        for moment in range(recording.moment_count):
            current = recording.pictures_at(moment)
            links = self._find_resting(moment, previous, current)
            for before, after in self._match(previous, current, doubt_ratio):
                is_free = before not in links and after not in links.values()
                if is_free and not touching[before] and not touching[after]:
                    links[before] = after
            for before, after in links.items():
                piece[after] = piece[before]
            for picture in current:
                if piece[picture] == -1:
                    piece[picture] = next_piece
                    next_piece += 1
            previous = current
        return piece

    def _find_resting(
        self, moment: int, previous: np.ndarray, current: np.ndarray
    ) -> dict[int, int]:
        """Link the outlines that clearly lie where they were a moment before.

        This also follows animals that stand or lie side by side. If two outlines have
        merged, or one has slipped onto its neighbour, a second outline has a part in
        the same place, and that leaves doubt.
        """
        if len(previous) == 0 or len(current) == 0:
            return {}
        masks = self._recording.masks
        shared, before, after = compare_outlines(masks[moment - 1], masks[moment])
        same = shared / (before[:, None] + after - shared)
        rival = self._config.rival_overlap
        parts_before = (shared / before[:, None] > rival).sum(axis=1)
        parts_after = (shared / after > rival).sum(axis=0)
        is_clear = (parts_before[:, None] == 1) & (parts_after == 1)
        links = np.argwhere((same >= self._config.same_place_overlap) & is_clear)
        return {previous[row]: current[column] for row, column in links}

    def _match(
        self, previous: np.ndarray, current: np.ndarray, doubt_ratio: float
    ) -> list[tuple[int, int]]:
        """Link the outlines of two neighbouring moments where there is no doubt."""
        if len(previous) == 0 or len(current) == 0:
            return []
        steps = self._place[previous][:, None] - self._place[current][None]
        distance = np.linalg.norm(steps, axis=2)
        distance[distance > self._config.max_step_distance] = _IMPOSSIBLE
        return [
            (previous[row], current[column])
            for row, column in zip(*linear_sum_assignment(distance))
            if distance[row, column] != _IMPOSSIBLE
            and not self._is_doubtful(distance[row], doubt_ratio)
            and not self._is_doubtful(distance[:, column], doubt_ratio)
        ]

    def _is_doubtful(self, distances: np.ndarray, doubt_ratio: float) -> bool:
        """Check whether a second candidate is almost as close as the best one."""
        if len(distances) < 2:
            return False
        best, second = np.sort(distances)[:2]
        limit = doubt_ratio * max(best, self._config.noise_distance)
        return second <= min(limit, self._config.max_step_distance)

    def _find_touching(self) -> np.ndarray:
        """Mark the pictures in which the animal touches another one."""
        recording = self._recording
        mask_length = recording.body_length / recording.pixel_scale
        reach = max(1, round(self._config.touching_distance * mask_length))
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        touching = np.zeros(len(recording), bool)
        for moment in range(recording.moment_count):
            pictures = recording.pictures_at(moment)
            if len(pictures) < 2:
                continue
            anybody = recording.masks[moment] > 0
            for picture in pictures:
                own = recording.outline(picture)
                grown = cv2.dilate(own.astype(np.uint8), cross, iterations=reach) > 0
                touching[picture] = (grown & anybody & ~own).any()
        return touching


def find_ends(piece: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the first and the last picture of every piece, (K,) each.

    Args:
        piece: Piece number of each picture, (P,), with the pictures sorted by moment.
    """
    first = np.unique(piece, return_index=True)[1]
    last = len(piece) - 1 - np.unique(piece[::-1], return_index=True)[1]
    return first, last

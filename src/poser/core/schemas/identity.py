"""Settings and data models for naming animals by how they look."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class IdentityConfig:
    """The main numbers of the naming method, at the values they were tested with.

    Distances are in body lengths, and overlaps are shares from 0 to 1. Times are in
    moments: the video frames whose mask image is in use. In the tested recordings they
    are 0.4 to 0.5 seconds apart.
    """

    # Moments
    seconds_per_moment: float = 0.4  # mask images that follow closer are left out ...
    smallest_overlap: float = 0.7  # ... if the typical outline still lies on itself

    # Pieces
    max_step_distance: float = 0.8  # an animal cannot move further in one moment
    touching_distance: float = 0.05  # animals closer than this count as touching
    same_place_overlap: float = 0.6  # the outline of an animal that rests
    rival_overlap: float = 0.2  # a second outline with a larger share leaves doubt
    noise_distance: float = 0.08  # below this, distances are only noise
    doubt_ratio: float = 1.5  # doubt if the second-best match is within 1.5x the best
    motion_doubt_ratio: float = 3.0  # stricter, used only to measure movement

    # Pictures
    views_per_picture: int = 8  # video frames around the moment, if there are so many
    most_views: int = 200_000  # of all pictures together, which need 2 GB of memory

    # Head direction
    clear_motion: float = 0.1  # movement along the body that shows the head
    heading_epochs: int = 25
    heading_groups: int = 4
    heading_block: int = 150  # moments that are judged together
    heading_pause: int = 12  # moments left out between training and judging
    heading_image_weight: float = 0.3  # trust in the picture compared with movement
    turn_limit: float = 0.45  # below this, the body turned too much to compare

    # Fingerprints, learned without names
    fingerprint_size: int = 128
    fingerprint_steps: int = 2500
    fingerprint_learning_rate: float = 2e-3
    pictures_per_batch: int = 117
    sharpness: float = 0.2  # smaller is stricter about the closest wrong pictures

    # Names, learned from the examples
    name_steps: int = 400
    name_batch: int = 96
    name_seeds: tuple[int, ...] = (11, 22, 33)
    hint_moments: int = 16
    free_hint_weight: float = 0.5
    brake_weight: float = 0.05  # keeps the network close to its fingerprints

    # Paths
    longest_short_gap: int = 2
    longest_gap: int = 15
    longest_jump: float = 4.5
    normal_step: float = 1.6
    clear_continuation: float = 0.65  # so close that it is surely the same animal
    nest_distance: float = 0.9  # closer than this counts as being at the nest
    wrong_nest_penalty: float = 8.0
    broken_path_penalty: float = 3.0
    naming_reward: float = 10.0  # per picture, so that no piece is left out
    longest_search: float = 300.0  # seconds


@dataclass(frozen=True, slots=True)
class Masks:
    """The outlines of all animals, as one image per moment.

    Attributes:
        images: (moments, H, W). In each image every animal has its own number, and 0 is
            the background. An animal may have another number in the next image.
        frame_step: Video frames from one image to the next, or None if nobody knows.
        full_size: Height and width before the images were made smaller, or None.
        pixel_step: Rows and columns from one that was kept to the next.
    """

    images: np.ndarray
    frame_step: int | None = None
    full_size: tuple[int, int] | None = None
    pixel_step: int = 1


@dataclass(frozen=True, slots=True)
class PieceNames:
    """The name of every piece, and how sure it is. K is the number of pieces.

    Attributes:
        name: Index of the animal, (K,). -1 for a piece without a name.
        confidence: From 0 to 1, (K,). It puts pieces in order; it is not the share of
            right names.
    """

    name: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True, slots=True)
class Example:
    """One animal that a person named, as a place in the video."""

    frame: int
    x: float  # video pixels
    y: float
    animal: int  # index in the list of animals


@dataclass(frozen=True, slots=True)
class IdentityProgress:
    """What the method is doing now, and which share of this step is done."""

    step: str
    share: float

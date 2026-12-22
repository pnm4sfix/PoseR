"""Name every animal in a recording: all steps in the right order."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import torch

from poser.models.identity_nets import FingerprintNet

from ..exceptions import IdentityError
from ..schemas.identity import IdentityConfig, IdentityProgress, PieceNames
from ..settings import resolve_device
from .fingerprints import FingerprintTrainer
from .heading import HeadingEstimator, split_at_turns
from .naming import NameTrainer
from .paths import PathBuilder
from .pictures import AnimalPictures, CropBuilder
from .pieces import PieceTracker
from .recording import Recording

log = logging.getLogger(__name__)


class IdentityPipeline:
    """Names every animal in a recording, from a few examples.

    Attributes:
        recording: The outlines of the animals.
        piece: Piece number of each picture, (P,). A piece follows one animal for as
            long as there is no doubt, so it is named as a whole.
        names: The names that the software found. There are none before the first
            training.
        head_right: Chance that the head is at the right end of the body, (P,). 0.5
            before the first training.
    """

    def __init__(
        self, recording: Recording, config: IdentityConfig | None = None
    ) -> None:
        self._config = config or IdentityConfig()
        self._tracker = PieceTracker(self._config, recording)
        self._pictures: AnimalPictures | None = None
        self._network: FingerprintNet | None = None
        self.recording = recording
        self.piece = self._tracker.track(self._config.doubt_ratio)
        count = int(self.piece.max()) + 1
        self.names = PieceNames(np.full(count, -1), np.zeros(count))
        self.head_right = np.full(len(recording), 0.5)
        log.info("Followed the animals through %d pieces", count)

    def iter_training(
        self, animals: list[str], given: dict[int, int], nests: list[np.ndarray]
    ) -> Iterator[IdentityProgress]:
        """Learn the animals and name every piece, reporting each step.

        The first call also learns to tell the animals apart. That takes the longest
        and needs no names, so later calls with more examples reuse it.

        Args:
            animals: The names of all animals.
            given: Index of the animal in each piece that a person named.
            nests: Corner points of each hiding place, as x, y in video pixels.

        Raises:
            IdentityError: If an animal has no example, or a frame shows more animals
                than there are names.
        """
        self._check(animals, given)
        device = resolve_device()
        if self._network is None:
            yield from self._iter_learning_looks(len(animals), device)

        trainer = NameTrainer(
            self._config,
            self._network,
            self.recording.moment,
            self.piece,
            self._pictures,
            device,
        )
        examples = [
            [piece for piece, name in given.items() if name == animal]
            for animal in range(len(animals))
        ]
        for share in trainer.iter_training(examples):
            yield IdentityProgress("Learning the names", share)

        yield IdentityProgress("Joining the pieces to one path per animal", 0)
        paths = PathBuilder(self._config, self.recording, self.piece, nests)
        self.names = paths.build(trainer.chances, given)
        log.info(
            "Named %d of %d pieces from %d examples",
            (self.names.name >= 0).sum(),
            len(self.names.name),
            len(given),
        )

    def find_piece(self, frame: float, x: float, y: float) -> int | None:
        """Find the piece of the animal at a place in the video, or None."""
        picture = self.recording.picture_at(frame, x, y)
        return None if picture is None else int(self.piece[picture])

    def _check(self, animals: list[str], given: dict[int, int]) -> None:
        """Find mistakes now, and not after minutes of training."""
        outlines = np.bincount(self.recording.moment)
        if outlines.max() > len(animals):
            frame = outlines.argmax() * self.recording.frame_step
            raise IdentityError(
                f"Frame {frame:,} shows {outlines.max()} animals, but the list has "
                f"{len(animals)}. Add the missing names, or correct the masks."
            )
        unseen = [name for i, name in enumerate(animals) if i not in given.values()]
        if unseen:
            raise IdentityError(
                f"There is no example of {', '.join(unseen)} yet. Name at least one "
                "piece of every animal."
            )

    def _iter_learning_looks(
        self, animal_count: int, device: torch.device
    ) -> Iterator[IdentityProgress]:
        """Learn to tell the animals apart, without names."""
        config, recording = self._config, self.recording
        yield IdentityProgress("Cutting the animals out of the video", 0)
        motion_piece = self._tracker.track(
            config.motion_doubt_ratio, stop_when_touching=False
        )
        pictures = CropBuilder(config, recording, motion_piece).build()

        heading = HeadingEstimator(config, recording, self.piece, pictures, device)
        for share in heading.iter_training():
            yield IdentityProgress("Finding the heads", share)
        self.head_right = heading.head_right
        pictures.turn_heads_right(self.head_right)

        part = split_at_turns(self.piece, recording.angle, config.turn_limit)
        fingerprints = FingerprintTrainer(
            config, recording.moment, self.piece, part, pictures, device
        )
        for share in fingerprints.iter_training(animal_count):
            yield IdentityProgress("Learning to tell the animals apart", share)
        self._pictures, self._network = pictures, fingerprints.network

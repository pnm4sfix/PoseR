"""Keep who is who in one recording: a person's names and the software's."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import asdict

import numpy as np

from ..exceptions import IdentityError
from ..schemas.identity import Example, IdentityProgress, PieceNames
from .pieces import find_ends
from .pipeline import IdentityPipeline

log = logging.getLogger(__name__)


class IdentityProject:
    """The animals of one recording, and which piece shows which animal.

    A name that a person gave always wins over one that the software found. K is the
    number of pieces.

    Attributes:
        animals: The names of all animals. Everywhere else an animal is its index here.
        examples: The animal in each piece that a person named.
        names: The name of every piece, from the person or from the software.
        nests: Corner points of each hiding place, as x, y in video pixels.
        length: Number of pictures in each piece, (K,).
        start_frame: First video frame of each piece, (K,).
        end_frame: Last video frame of each piece, (K,).
    """

    def __init__(self, pipeline: IdentityPipeline, animals: list[str]) -> None:
        self.pipeline = pipeline
        self.animals = animals
        self.examples: dict[int, int] = {}
        self.nests: list[np.ndarray] = []
        self.length = np.bincount(pipeline.piece)
        first, last = find_ends(pipeline.piece)
        frame = pipeline.recording.moment * pipeline.recording.frame_step
        self.start_frame, self.end_frame = frame[first], frame[last]
        self.names: PieceNames
        self._merge_names()

    def set_animals(self, animals: list[str]) -> None:
        """Change the animals, and forget the pieces of those that are gone."""
        self.animals = animals
        self.examples = {p: a for p, a in self.examples.items() if a < len(animals)}
        self._merge_names()

    def give(self, piece: int, animal: int) -> None:
        """Name a piece, or change its name.

        Raises:
            IdentityError: If a person already gave this name to another animal that is
                seen at the same time.
        """
        together = self._seen_together(piece)
        for other, name in self.examples.items():
            if name == animal and other != piece and together[other]:
                frame = max(self.start_frame[piece], self.start_frame[other])
                raise IdentityError(
                    f"{self.animals[animal]} is already another animal in frame "
                    f"{frame:,}."
                )
        # Plain numbers: a numpy number cannot be saved in a session file.
        self.examples[int(piece)] = int(animal)
        self._merge_names()

    def take_back(self, piece: int) -> None:
        """Remove the name that a person gave to a piece."""
        self.examples.pop(piece, None)
        self._merge_names()

    def describe(self, piece: int) -> str:
        """Return the name of a piece, with a number if the software found it.

        The number goes from 0 to 1. It puts pieces in order, but it is not the chance
        that the name is right.
        """
        animal = self.names.name[piece]
        if animal < 0:
            return ""
        if piece in self.examples:
            return self.animals[animal]
        return f"{self.animals[animal]} {self.names.confidence[piece]:.2f}"

    def list_doubtful(self) -> np.ndarray:
        """List the pieces that probably hold a wrong picture, the most first.

        Before the first training these are all pieces without a name, the longest
        first. Ordering by confidence alone would put pieces of a single picture first,
        and checking those improves the result much less.
        """
        wrong_pictures = (1 - self.names.confidence) * self.length
        order = np.argsort(-wrong_pictures, kind="stable")
        return order[wrong_pictures[order] >= 1]

    def count_examples(self) -> list[int]:
        """Count the pictures of each animal in the pieces that a person named."""
        counts = [0] * len(self.animals)
        for piece, animal in self.examples.items():
            counts[animal] += int(self.length[piece])
        return counts

    def iter_training(self) -> Iterator[IdentityProgress]:
        """Learn from the examples and name every other piece, reporting each step."""
        yield from self.pipeline.iter_training(
            list(self.animals), dict(self.examples), list(self.nests)
        )
        self._merge_names()

    def to_dict(self) -> dict:
        """Return what a person did, ready for a session file.

        Each example is saved as a place in the video. That stays right even if a later
        version cuts the pieces in another way.
        """
        recording, places = self.pipeline.recording, []
        for piece, animal in self.examples.items():
            pictures = np.flatnonzero(self.pipeline.piece == piece)
            picture = pictures[len(pictures) // 2]
            pixels = np.argwhere(recording.outline(picture))
            place = pixels[len(pixels) // 2] * recording.pixel_scale
            y, x = place + recording.pixel_offset
            frame = recording.moment[picture] * recording.frame_step
            places.append(Example(int(frame), float(x), float(y), animal))
        return {
            "animals": self.animals,
            "examples": [asdict(place) for place in places],
            "nests": [corners.tolist() for corners in self.nests],
        }

    def restore(self, saved: dict) -> int:
        """Repeat what to_dict has saved.

        Returns:
            The number of examples that do not fit the masks: there is no animal at that
            place, or the same animal is in two places.
        """
        self.set_animals(list(saved["animals"]))
        self.nests = [np.array(corners, float) for corners in saved["nests"]]
        places = [Example(**place) for place in saved["examples"]]
        lost = 0
        for place in places:
            if place.animal >= len(self.animals):  # removed before the masks were open
                continue
            piece = self.pipeline.find_piece(place.frame, place.x, place.y)
            try:
                if piece is None:
                    raise IdentityError(f"There is no animal at {place}")
                self.give(piece, place.animal)
            except IdentityError as exc:
                log.warning("A saved name is left out: %s", exc)
                lost += 1
        return lost

    def _merge_names(self) -> None:
        """Put the names of the person over those of the software."""
        name = self.pipeline.names.name.copy()
        confidence = self.pipeline.names.confidence.copy()
        is_wrong = name >= len(self.animals)  # that animal was removed
        for piece, animal in self.examples.items():
            # An animal is not in two places, so the software was wrong elsewhere.
            is_wrong |= (name == animal) & self._seen_together(piece)
        name[is_wrong], confidence[is_wrong] = -1, 0
        for piece, animal in self.examples.items():
            name[piece], confidence[piece] = animal, 1
        self.names = PieceNames(name, confidence)

    def _seen_together(self, piece: int) -> np.ndarray:
        """Mark the pieces that are seen at the same time as this one, (K,)."""
        starts_before = self.start_frame <= self.end_frame[piece]
        ends_after = self.end_frame >= self.start_frame[piece]
        return starts_before & ends_after

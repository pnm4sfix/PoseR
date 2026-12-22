"""Find the head from movement, looks and neighbouring pictures."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from poser.models.identity_nets import HeadingNet

from ..schemas.identity import IdentityConfig
from .augmentation import wobble
from .pictures import AnimalPictures
from .recording import Recording

_BATCH = 128
_LEARNING_RATE = 2e-3
# Movement, in body lengths per moment, that makes the direction fairly sure.
_CONVINCING_MOTION = 0.066


class HeadingEstimator:
    """Finds out on which side of each picture the head is.

    Nobody labels heads. Animals usually run head first, so a network learns from
    the moving ones what a head looks like, and then judges the ones that sit still.
    The pictures of one piece help each other.

    Args:
        piece: Piece number of each picture, (P,).

    Attributes:
        head_right: Chance that the head is on the right side, (P,). None before
            iter_training has finished.
    """

    def __init__(
        self,
        config: IdentityConfig,
        recording: Recording,
        piece: np.ndarray,
        pictures: AnimalPictures,
        device: torch.device,
    ) -> None:
        self._config = config
        self._moment = recording.moment
        self._moment_count = recording.moment_count
        self._angle = np.radians(recording.angle)
        self._piece = piece
        self._pictures = pictures
        self._device = device
        self.head_right: np.ndarray | None = None

    def iter_training(self) -> Iterator[float]:
        """Find the heads, yielding the share of the work that is done.

        No picture is judged by a network that was trained on it: the video is split
        into groups of minutes, and each group is judged by a network trained on the
        other groups.
        """
        torch.manual_seed(0)
        random = np.random.default_rng(0)
        groups = self._config.heading_groups
        is_moving = np.abs(self._pictures.body_motion) > self._config.clear_motion
        looks = np.zeros(len(self._piece), np.float32)
        for group in range(groups):
            is_training, is_judged = self._split_moments(group)
            chosen = np.flatnonzero(is_training & is_moving)
            if len(chosen) == 0:  # nobody runs, so there is nothing to learn from
                continue
            network = HeadingNet().to(self._device)
            for share in self._iter_epochs(network, chosen, random):
                yield (group + share) / groups
            looks[is_judged] = self._judge(network, np.flatnonzero(is_judged))
        self.head_right = self._combine(looks)

    def _split_moments(self, group: int) -> tuple[np.ndarray, np.ndarray]:
        """Mark the pictures to train on and to judge, with a pause between them."""
        config = self._config
        groups = config.heading_groups
        # A short video gets shorter blocks, so that every group has one.
        block = max(1, min(config.heading_block, self._moment_count // groups))
        is_judged = np.arange(self._moment_count) // block % groups == group
        pause = np.ones(2 * config.heading_pause + 1)
        reach = np.convolve(is_judged.astype(float), pause)[config.heading_pause :]
        too_close = reach[: self._moment_count] > 0
        return ~too_close[self._moment], is_judged[self._moment]

    def _collect_batch(self, chosen: np.ndarray, views: np.ndarray) -> torch.Tensor:
        """Collect pictures without background, with background, and the outline."""
        layers = [
            self._pictures.inside[chosen, views],
            self._pictures.with_background[chosen, views],
            self._pictures.coverage[chosen],
        ]
        images = np.stack(layers, axis=1).astype(np.float32)
        return torch.from_numpy(images).to(self._device)

    def _vary(self, images: torch.Tensor) -> torch.Tensor:
        """Change position and brightness a little."""
        images = wobble(images, degrees=15, scale=(0.9, 1.1), shift=(2, 2))
        looks, outline = images[:, :2], images[:, 2:]
        size = (len(images), 1, 1, 1)
        contrast = torch.empty(size, device=self._device).uniform_(0.8, 1.25)
        brightness = torch.empty(size, device=self._device).uniform_(-0.2, 0.2)
        noise = 0.08 * torch.randn_like(looks)
        looks = looks * contrast + brightness * outline + noise
        return torch.cat([looks, outline], dim=1)

    def _iter_epochs(
        self, network: HeadingNet, chosen: np.ndarray, random: np.random.Generator
    ) -> Iterator[float]:
        """Teach a network with moving animals, whose head direction is known."""
        epochs = self._config.heading_epochs
        head_on_right = (self._pictures.body_motion > 0).astype(np.float32)
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=_LEARNING_RATE, weight_decay=1e-3
        )
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, _LEARNING_RATE, epochs * int(np.ceil(len(chosen) / _BATCH))
        )
        network.train()
        for epoch in range(epochs):
            shuffled = random.permutation(chosen)
            for start in range(0, len(shuffled), _BATCH):
                batch = shuffled[start : start + _BATCH]
                views = random.integers(0, len(self._config.view_offsets), len(batch))
                answer = network(self._vary(self._collect_batch(batch, views)))
                target = torch.from_numpy(head_on_right[batch]).to(self._device)
                loss = F.binary_cross_entropy_with_logits(answer, target)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
            yield (epoch + 1) / epochs

    @torch.no_grad()
    def _judge(self, network: HeadingNet, chosen: np.ndarray) -> np.ndarray:
        """Average the network's answers over all views."""
        network.eval()
        view_count = len(self._config.view_offsets)
        total = np.zeros(len(chosen), np.float32)
        for view in range(view_count):
            for start in range(0, len(chosen), 512):
                part = chosen[start : start + 512]
                images = self._collect_batch(part, np.full(len(part), view))
                total[start : start + 512] += network(images).cpu().numpy()
        return total / view_count

    def _combine(self, looks: np.ndarray) -> np.ndarray:
        """Combine movement, looks and neighbours to a chance per picture."""
        weight = self._config.heading_image_weight
        evidence = self._weigh_movement() + weight * looks
        chance = np.zeros(len(evidence))
        for number in np.unique(self._piece):
            members = np.flatnonzero(self._piece == number)
            chance[members] = share_with_neighbours(
                evidence[members], self._angle[members]
            )
        return chance

    def _weigh_movement(self) -> np.ndarray:
        """Turn movement into evidence: fast movement counts more than slow."""
        motion = self._pictures.body_motion
        is_sure = 1 - np.exp(-np.abs(motion) / _CONVINCING_MOTION)
        chance_correct = 0.5 + 0.49 * is_sure
        return np.sign(motion) * np.log(chance_correct / (1 - chance_correct))


def share_with_neighbours(evidence: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Let the pictures of one piece help each other to find the head.

    It walks through the piece forwards and backwards and collects evidence from both
    sides. This is the forward-backward method for a hidden Markov model with two
    states: head on the right and head on the left.

    Args:
        evidence: Evidence of each picture alone; positive means head on the right.
        angle: Direction of the body axis, in radians.

    Returns:
        The chance that the head is on the right, for each picture.
    """
    half = 0.5 * np.clip(evidence, -30, 30)
    own = np.exp(np.stack([half, -half], axis=1))
    transitions = []
    for turn in np.cos(np.diff(angle)):
        stay = 0.5 + 0.47 * np.clip((abs(turn) - 0.2) / 0.4, 0, 1)
        table = np.array([[stay, 1 - stay], [1 - stay, stay]])
        # Below 0 the cut-out itself was turned around, so the sides swap.
        transitions.append(table[:, ::-1] if turn < 0 else table)

    from_left = np.zeros_like(own)
    from_left[0] = own[0] / own[0].sum()
    for i in range(1, len(own)):
        value = (from_left[i - 1] @ transitions[i - 1]) * own[i]
        from_left[i] = value / value.sum()
    from_right = np.ones_like(own)
    for i in range(len(own) - 2, -1, -1):
        value = transitions[i] @ (own[i + 1] * from_right[i + 1])
        from_right[i] = value / value.sum()
    both = from_left * from_right
    return both[:, 0] / both.sum(axis=1)


def split_at_turns(
    piece: np.ndarray, angle: np.ndarray, turn_limit: float
) -> np.ndarray:
    """Split pieces where the body turns too fast to compare its two sides.

    Args:
        angle: Direction of the body axis of each picture in degrees, (P,).
        turn_limit: Smallest cosine between two pictures that can be compared.

    Returns:
        The part number of each picture, (P,). A part never spans two pieces.
    """
    part = np.zeros(len(piece), int)
    next_part = 0
    for number in np.unique(piece):
        members = np.flatnonzero(piece == number)
        similarity = np.abs(np.cos(np.diff(np.radians(angle[members]))))
        turns = np.concatenate([[0], np.cumsum(similarity < turn_limit)])
        part[members] = next_part + turns
        next_part = part[members].max() + 1
    return part

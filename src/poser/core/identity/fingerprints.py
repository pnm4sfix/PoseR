"""Learn to tell animals apart, without names."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from poser.models.identity_nets import FingerprintNet

from ..schemas.identity import IdentityConfig
from .augmentation import PictureAugmenter
from .pictures import AnimalPictures, to_tensor


class PairSampler:
    """Finds pairs of pictures that show the same animal, without using names.

    Args:
        moment: Moment of each picture, (P,).
        part: Part number of each picture, (P,). All pictures in a part show one
            animal that did not turn sharply.
    """

    def __init__(self, moment: np.ndarray, part: np.ndarray) -> None:
        self._moment = moment
        self._part = part
        self._members_of_part = {n: np.flatnonzero(part == n) for n in np.unique(part)}

    def pick_pictures(self, count: int, random: np.random.Generator) -> np.ndarray:
        """Pick random moments with about so many pictures, and return all of them."""
        moments = np.unique(self._moment)
        count = round(count * len(moments) / len(self._moment))
        chosen = random.choice(moments, min(count, len(moments)), replace=False)
        return np.concatenate([np.flatnonzero(self._moment == m) for m in chosen])

    def find_partner(self, picture: int, random: np.random.Generator) -> int:
        """Find another picture of the same animal, or return the picture itself.

        Partners at least 2 moments away are preferred, because direct neighbours
        look almost identical and teach little.
        """
        members = self._members_of_part[self._part[picture]]
        distant = members[np.abs(self._moment[members] - self._moment[picture]) >= 2]
        for candidates in (distant, members[members != picture]):
            if len(candidates) > 0:
                return int(random.choice(candidates))
        return picture


class FingerprintTrainer:
    """Teaches a network to give each animal its own fingerprint, without names.

    The video holds free examples. Two pictures of one piece show the same animal,
    and two animals in one moment are different. The network learns to find, among
    many pictures, the one that shows the same animal.

    Args:
        moment: Moment of each picture, (P,).
        piece: Piece number of each picture, (P,).
        part: Part number of each picture, (P,), from split_at_turns.
        pictures: The cut-out pictures, with all heads on the right.

    Attributes:
        network: The network, trained once iter_training has finished.
    """

    def __init__(
        self,
        config: IdentityConfig,
        moment: np.ndarray,
        piece: np.ndarray,
        part: np.ndarray,
        pictures: AnimalPictures,
        device: torch.device,
    ) -> None:
        self._config = config
        self._moment = moment
        self._piece = piece
        self._pictures = pictures
        self._device = device
        self._sampler = PairSampler(moment, part)
        self._augment = PictureAugmenter(strong_shadows=True)
        torch.manual_seed(0)
        self.network = FingerprintNet(config.fingerprint_size).to(device)

    def iter_training(self, animal_count: int) -> Iterator[float]:
        """Train the network, yielding the share of the work that is done."""
        config, network = self._config, self.network
        random = np.random.default_rng(0)
        rate, steps = config.fingerprint_learning_rate, config.fingerprint_steps
        optimiser = torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=5e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, rate, total_steps=steps, pct_start=0.1
        )
        network.train()
        for step in range(steps):
            loss = self._play_one_round(random, 1 / animal_count)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            if step % 25 == 0:
                yield step / steps
        network.eval()

    def _play_one_round(
        self, random: np.random.Generator, chance_same_animal: float
    ) -> torch.Tensor:
        """Show one batch of pictures with their partners, and measure the error."""
        first = self._sampler.pick_pictures(self._config.pictures_per_batch, random)
        partner = np.array([self._sampler.find_partner(p, random) for p in first])
        chosen = np.concatenate([first, partner])
        views = self._pick_views(first, partner, random)
        images = to_tensor(self._pictures.with_background[chosen, views], self._device)
        coverage = to_tensor(self._pictures.coverage[chosen], self._device)
        numbers = self.network.for_comparing(self._augment(images, coverage))
        return self._measure_error(numbers @ numbers.T, chosen, chance_same_animal)

    def _pick_views(
        self, first: np.ndarray, partner: np.ndarray, random: np.random.Generator
    ) -> np.ndarray:
        """Pick one view per picture; a picture paired with itself gets two views.

        If the video has no frames between two masks, there is only one view to pick.
        """
        count = self._pictures.view_count
        views = random.integers(0, count, len(first))
        any_view = random.integers(0, count, len(first))
        other_view = (
            views + random.integers(min(1, count - 1), count, len(first))
        ) % count
        partner_views = np.where(partner == first, other_view, any_view)
        return np.concatenate([views, partner_views])

    def _measure_error(
        self, similarity: torch.Tensor, chosen: np.ndarray, chance_same_animal: float
    ) -> torch.Tensor:
        """Measure how badly the network finds the partners.

        This is the InfoNCE loss with the correction of Chuang et al. 2020, "Debiased
        Contrastive Learning".

        Args:
            similarity: Similarity of every chosen picture with every other.
            chosen: The first picture of each pair, then the partners in that order.
            chance_same_animal: How often a random other picture shows the same animal.
        """
        pairs = len(chosen) // 2
        each = torch.arange(2 * pairs, device=self._device)
        piece = torch.from_numpy(self._piece[chosen]).to(self._device)
        moment = torch.from_numpy(self._moment[chosen[:pairs]]).to(self._device)
        same_piece = piece[:, None] == piece[None, :]
        same_moment = torch.zeros_like(same_piece)
        same_moment[:pairs, :pairs] = moment[:, None] == moment[None, :]

        weight = torch.exp(similarity / self._config.sharpness)
        partner_weight = weight[each, each.roll(pairs)]
        surely_different = (weight * (same_moment & ~same_piece)).sum(dim=1)

        # Any other picture may show the same animal, so that share is taken away.
        unknown = ~same_moment & ~same_piece
        count = unknown.sum(dim=1).float()
        expected = count * chance_same_animal * partner_weight
        others = (weight * unknown).sum(dim=1) - expected
        smallest_possible = count * np.exp(-1 / self._config.sharpness)
        others = torch.maximum(others / (1 - chance_same_animal), smallest_possible)
        wrong = surely_different + others
        return -torch.log(partner_weight / (partner_weight + wrong)).mean()

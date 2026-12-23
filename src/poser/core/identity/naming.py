"""Learn the names of the animals from a few examples."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from poser.models.identity_nets import FingerprintNet

from ..schemas.identity import IdentityConfig
from .augmentation import PictureAugmenter
from .pictures import AnimalPictures, to_tensor


class NameTrainer:
    """Teaches the names, using examples, free hints and a brake.

    The free hints need no names: pictures of one piece share a name, and animals in
    one moment do not. The brake keeps the network close to what it learned before,
    so that a few examples cannot spoil what thousands of pictures taught.

    Args:
        start: The network that already tells the animals apart.
        moment: Moment of each picture, (P,).
        piece: Piece number of each picture, (P,).
        pictures: The cut-out pictures, with all heads on the right.

    Attributes:
        chances: The chance of each of N names for each picture, (P, N), averaged
            over several runs. None before iter_training has finished.
    """

    def __init__(
        self,
        config: IdentityConfig,
        start: FingerprintNet,
        moment: np.ndarray,
        piece: np.ndarray,
        pictures: AnimalPictures,
        device: torch.device,
    ) -> None:
        self._config = config
        self._start = start
        self._moment = moment
        self._piece = piece
        self._pictures = pictures
        self._device = device
        self._augment = PictureAugmenter(strong_shadows=False)
        self.chances: np.ndarray | None = None

    def iter_training(self, examples: list[list[int]]) -> Iterator[float]:
        """Learn the names, yielding the share of the work that is done.

        Training involves chance, so it runs a few times and the answers are averaged.

        Args:
            examples: The pieces that a person named, one list per animal.
        """
        named = [
            [np.flatnonzero(self._piece == piece) for piece in pieces]
            for pieces in examples
        ]
        runs = []
        for number, seed in enumerate(self._config.name_seeds):
            torch.manual_seed(seed)
            network = FingerprintNet(self._config.fingerprint_size).to(self._device)
            network.load_state_dict(self._start.state_dict())
            names = nn.Linear(self._config.fingerprint_size, len(examples))
            names = names.to(self._device)
            for share in self._iter_steps(network, names, named, seed):
                yield (number + share) / len(self._config.name_seeds)
            runs.append(self._predict(nn.Sequential(network, names).eval()))
        self.chances = np.mean(runs, axis=0)

    def _iter_steps(
        self,
        network: FingerprintNet,
        names: nn.Linear,
        named: list[list[np.ndarray]],
        seed: int,
    ) -> Iterator[float]:
        """Continue training with examples, free hints and the brake."""
        random = np.random.default_rng(seed)
        model = nn.Sequential(network, names).train()
        before = [weights.detach().clone() for weights in network.parameters()]
        optimiser = torch.optim.AdamW(
            [
                {"params": network.parameters(), "lr": 2e-4, "weight_decay": 0.0},
                {"params": names.parameters(), "lr": 3e-3, "weight_decay": 1e-3},
            ]
        )
        for step in range(self._config.name_steps):
            now = network.parameters()
            drift = sum(((new - old) ** 2).sum() for new, old in zip(now, before))
            loss = self._measure_error(model, named, random)
            loss = loss + self._config.brake_weight * drift
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            if step % 25 == 0:
                yield step / self._config.name_steps

    def _measure_error(
        self,
        model: nn.Module,
        named: list[list[np.ndarray]],
        random: np.random.Generator,
    ) -> torch.Tensor:
        """Measure the error on examples and on free hints for one round.

        Args:
            named: The pictures of each named piece, for each animal.
        """
        # Every animal gets the same number of turns, and so does each of its pieces:
        # the pictures of a long piece look much alike.
        animal = np.arange(self._config.name_batch) % len(named)
        pieces = [
            named[number][random.integers(len(named[number]))] for number in animal
        ]
        examples = np.array([random.choice(pictures) for pictures in pieces])
        moments = np.unique(self._moment)
        count = min(self._config.hint_moments, len(moments))
        hint_moments = random.choice(moments, count, replace=False)
        hinted = np.flatnonzero(np.isin(self._moment, hint_moments))
        same_piece = [np.flatnonzero(self._piece == self._piece[p]) for p in hinted]
        partners = np.array([random.choice(members) for members in same_piece])

        chosen = np.concatenate([examples, hinted, partners])
        views = random.integers(0, self._pictures.view_count, len(chosen))
        images = to_tensor(self._pictures.with_background[chosen, views], self._device)
        coverage = to_tensor(self._pictures.coverage[chosen], self._device)
        scores = model(self._augment(images, coverage))
        for_examples, for_hinted, for_partners = scores.split(
            [len(examples), len(hinted), len(partners)]
        )
        # On Windows, older versions of numpy count with 32 bits.
        target = torch.from_numpy(animal).long().to(self._device)
        example_error = F.cross_entropy(for_examples, target, label_smoothing=0.1)
        hint_error = self._measure_hint_error(
            for_hinted.softmax(dim=1), for_partners.softmax(dim=1), hinted
        )
        return example_error + self._config.free_hint_weight * hint_error

    def _measure_hint_error(
        self, chances: torch.Tensor, partner_chances: torch.Tensor, hinted: np.ndarray
    ) -> torch.Tensor:
        """Measure how often the free hints are broken.

        Args:
            chances: Name chances of the hinted pictures.
            partner_chances: Name chances of a picture from the same piece.
        """
        tiny = 1e-6  # avoids the logarithm of zero
        same_name = (chances * partner_chances).sum(dim=1)
        same_piece_error = -torch.log(same_name + tiny).mean()
        moment = torch.from_numpy(self._moment[hinted]).to(self._device)
        neighbours = moment[:, None] == moment[None, :]
        neighbours.fill_diagonal_(False)
        if not neighbours.any():
            return same_piece_error
        shared_name = (chances @ chances.T)[neighbours]
        return same_piece_error - torch.log(1 - shared_name + tiny).mean()

    @torch.no_grad()
    def _predict(self, model: nn.Module) -> np.ndarray:
        """Name every picture, averaging over all views and both head directions.

        Each head direction counts as much as we believe in it.
        """
        inside, head_right = self._pictures.inside, self._pictures.head_right
        view_count = self._pictures.view_count
        total = 0
        for turn, belief in ((1, head_right), (-1, 1 - head_right)):
            for view in range(view_count):
                images = inside[:, view, ::turn, ::turn]
                log_chances = [
                    F.log_softmax(model(to_tensor(batch, self._device)), dim=1).cpu()
                    for batch in np.array_split(images, len(images) // 512 + 1)
                ]
                total = total + belief[:, None] * torch.cat(log_chances).numpy()
        chances = np.exp((total - total.max(axis=1, keepdims=True)) / view_count)
        return chances / chances.sum(axis=1, keepdims=True)

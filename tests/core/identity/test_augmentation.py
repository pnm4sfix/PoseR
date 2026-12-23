"""Tests for poser.core.identity.augmentation."""

from __future__ import annotations

import pytest
import torch

from poser.core.identity.augmentation import PictureAugmenter, wobble
from poser.models.identity_nets import PICTURE_HEIGHT, PICTURE_WIDTH


def _animals(count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Make pictures of an animal with a bright mark on its left side."""
    images = torch.zeros(count, 1, PICTURE_HEIGHT, PICTURE_WIDTH)
    images[:, :, 11:17, 34:40] = 6
    coverage = torch.zeros_like(images)
    coverage[:, :, 10:30, 14:58] = 1
    return images, coverage


def test_no_wobble_changes_nothing():
    images, _ = _animals(2)

    same = wobble(images, degrees=0, scale=(1, 1), shift=(0, 0))

    torch.testing.assert_close(same, images, atol=1e-4, rtol=0)


def test_wobble_moves_every_picture_in_its_own_way():
    torch.manual_seed(0)
    images, _ = _animals(8)

    changed = wobble(images, degrees=20, scale=(0.85, 1.15), shift=(3, 2))

    difference = (changed[1:] - changed[:1]).abs().flatten(1).max(dim=1).values
    assert (difference > 1).all()


@pytest.mark.parametrize("strong_shadows", [True, False])
def test_a_mark_never_changes_sides(strong_shadows):
    torch.manual_seed(0)
    images, coverage = _animals(200)

    changed = PictureAugmenter(strong_shadows)(images, coverage)

    smooth = torch.nn.functional.avg_pool2d(changed, 5, stride=1, padding=2)
    row = smooth.flatten(1).argmax(dim=1) // PICTURE_WIDTH
    assert (row < PICTURE_HEIGHT / 2).all()


def test_the_background_is_removed():
    torch.manual_seed(0)
    images, coverage = _animals(20)

    changed = PictureAugmenter(strong_shadows=True)(images + 1, coverage)

    corners = changed[:, :, [0, 0, -1, -1], [0, -1, 0, -1]]
    assert (corners == 0).all()

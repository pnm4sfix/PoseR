"""Tests for poser.models.identity_nets."""

from __future__ import annotations

import torch

from poser.models.identity_nets import (
    PICTURE_HEIGHT,
    PICTURE_WIDTH,
    FingerprintNet,
    HeadingNet,
)


def test_a_picture_and_its_turned_copy_get_opposite_answers():
    torch.manual_seed(0)
    network = HeadingNet().eval()
    images = torch.rand(4, 3, PICTURE_HEIGHT, PICTURE_WIDTH)

    answer = network(images)
    turned = network(torch.flip(images, dims=(2, 3)))

    assert answer.shape == (4,)
    torch.testing.assert_close(turned, -answer)


def test_numbers_for_comparing_have_length_one():
    network = FingerprintNet(fingerprint_size=16).eval()
    images = torch.rand(4, 1, PICTURE_HEIGHT, PICTURE_WIDTH)

    assert network(images).shape == (4, 16)
    length = network.for_comparing(images).norm(dim=1)
    torch.testing.assert_close(length, torch.ones(4))

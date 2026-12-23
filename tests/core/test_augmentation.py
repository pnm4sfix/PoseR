"""Tests for poser.core.augmentation."""

from __future__ import annotations

import numpy as np
import pytest

from poser.core.augmentation import (
    jitter_transform,
    rotate_transform,
    scale_transform,
    shear_transform,
)

COPIES = 500


@pytest.fixture
def arrow() -> np.ndarray:
    """A clip, (C, T, V, M), of one frame with the points (1, 0) and (0, 1)."""
    np.random.seed(20261222)
    return np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.9]]).reshape(3, 1, 2, 1)


def test_rotation_stays_within_the_given_angle(arrow):
    turned = rotate_transform(arrow, COPIES, 5.0)[:, :, 0, 0, 0]

    degrees = np.degrees(np.arctan2(turned[:, 1], turned[:, 0]))
    assert -5 <= degrees.min() < -4 and 4 < degrees.max() <= 5


def test_jitter_stays_within_the_given_shift(arrow):
    shift = (jitter_transform(arrow, COPIES, 0.5) - arrow)[:, :2]

    assert -0.5 <= shift.min() < -0.4 and 0.4 < shift.max() <= 0.5


def test_scale_stays_within_the_given_range(arrow):
    factor = scale_transform(arrow, COPIES, (0.8, 1.2))[:, 0, 0, 0, 0]

    assert 0.8 <= factor.min() < 0.85 and 1.15 < factor.max() <= 1.2


def test_shear_stays_within_the_given_factor(arrow):
    sheared = shear_transform(arrow, COPIES, 0.1)[:, :, 0, :, 0]

    x_factor, y_factor = sheared[:, 0, 1], sheared[:, 1, 0]
    assert -0.1 <= x_factor.min() < -0.08 and 0.08 < x_factor.max() <= 0.1
    assert 0 <= y_factor.min() < 0.02 and 0.08 < y_factor.max() <= 0.1

"""Tests for poser.core.dataset."""

from __future__ import annotations

import numpy as np
import pytest

from poser.core import augmentation
from poser.core.dataset import PoseDataset
from poser.core.schemas import AugmentationConfig

SEED = 20260916
SWITCHES = ("rotate", "jitter", "scale", "shear", "roll", "fragment")


@pytest.fixture
def clips(rng) -> np.ndarray:
    """Synthetic pose clips, (N, C, T, V, M)."""
    return rng.normal(0, 1, (4, 3, 30, 5, 1)).astype(np.float32)


@pytest.mark.parametrize("enabled", SWITCHES)
def test_augmentation_applies_only_the_enabled_transform(clips, enabled):
    # Any switch being on used to apply rotate, jitter, scale and shear
    # together, so a switch that was off still changed the training data.
    # The switches roll and fragment did nothing.
    flags = dict.fromkeys(SWITCHES, False)
    flags[enabled] = True
    dataset = PoseDataset(
        data=clips,
        labels=np.zeros(4),
        transform=["pad"],
        T=30,
        augmentation=AugmentationConfig(**flags),
    )

    np.random.seed(SEED)
    sample, _ = dataset[0]
    np.random.seed(SEED)
    expected = getattr(augmentation, f"{enabled}_transform")(clips[0], 1)[0]

    np.testing.assert_allclose(sample.numpy(), expected.astype(np.float32))


def test_default_augmentation_is_what_poser_always_did(clips):
    dataset = PoseDataset(
        data=clips,
        labels=np.zeros(4),
        transform=["pad"],
        T=30,
        augmentation=AugmentationConfig(),
    )

    np.random.seed(SEED)
    sample, _ = dataset[0]
    np.random.seed(SEED)
    expected = augmentation.rotate_transform(clips[0], 1)[0]
    expected = augmentation.jitter_transform(expected, 1)[0]
    expected = augmentation.scale_transform(expected, 1)[0]

    np.testing.assert_allclose(sample.numpy(), expected.astype(np.float32))


def test_augment_flag_without_settings_applies_random_augmentation(clips):
    dataset = PoseDataset(
        data=clips, labels=np.zeros(4), transform=["pad"], T=30, augment=True
    )

    np.random.seed(SEED)
    sample, _ = dataset[0]
    np.random.seed(SEED)
    expected = augmentation.random_augmentation(clips[0])

    np.testing.assert_allclose(sample.numpy(), expected.astype(np.float32))


@pytest.mark.parametrize("per_frame", [True, False])
def test_missing_points_reach_the_network_as_zero(clips, per_frame):
    # A frame in which the animal was not found is NaN in a pose file. One of
    # them turned every weight of a decoder into NaN.
    clips[0, :, 7] = np.nan  # the whole animal
    clips[0, :, 9, 2] = np.nan  # one body point
    filled = np.nan_to_num(clips)
    options = {"transform": ["center", "align", "pad"], "center_node": 1, "T": 30}
    if per_frame:
        clips, filled = clips[0], filled[0]  # one recording, (C, T, V, M)
        options.update(preprocess_frame=True, window_size=10)
    index = 7 if per_frame else 0
    labels = np.zeros(30)

    clip, _ = PoseDataset(data=clips, labels=labels, **options)[index]
    expected, _ = PoseDataset(data=filled, labels=labels, **options)[index]

    np.testing.assert_array_equal(clip.numpy(), expected.numpy())

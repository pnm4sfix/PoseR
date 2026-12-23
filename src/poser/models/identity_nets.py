"""Networks that look at the picture of one animal, cut out and lying flat."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# Dots. Both networks are built for this size, so it is not a setting.
PICTURE_HEIGHT = 40
PICTURE_WIDTH = 72
# What is left of a picture after three blocks have halved it, times 32 channels.
_SUMMARY_SIZE = 32 * (PICTURE_HEIGHT // 8) * (PICTURE_WIDTH // 8)


def _convolution_block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Look at small 3 x 3 patches twice, then halve the picture."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class HeadingNet(nn.Module):
    """Judges whether the head is on the right side of a picture.

    It scores the picture as it is and turned around, and returns the difference. A
    picture and its turned copy therefore always get exactly opposite answers.
    """

    def __init__(self) -> None:
        super().__init__()
        self.score = nn.Sequential(
            _convolution_block(3, 24),
            _convolution_block(24, 48),
            _convolution_block(48, 96),
            nn.Conv2d(96, 32, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(_SUMMARY_SIZE, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one number per picture; above 0 means the head is on the right.

        Args:
            images: Without background, with background and outline, (B, 3, H, W).
        """
        # Turned by 180 degrees, which is not a mirror image.
        turned = torch.flip(images, dims=(2, 3))
        for_as_is, for_turned = self.score(torch.cat([images, turned]))[:, 0].chunk(2)
        return for_as_is - for_turned


class FingerprintNet(nn.Module):
    """Turns a picture (B, 1, H, W) into numbers that describe the animal."""

    def __init__(self, fingerprint_size: int) -> None:
        super().__init__()
        self.look = nn.Sequential(
            _convolution_block(1, 32),
            _convolution_block(32, 64),
            _convolution_block(64, 128),
            nn.Conv2d(128, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.summarise = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(_SUMMARY_SIZE, fingerprint_size),
            nn.BatchNorm1d(fingerprint_size),
            nn.ReLU(),
        )
        self.compare = nn.Sequential(
            nn.Linear(fingerprint_size, fingerprint_size),
            nn.ReLU(),
            nn.Linear(fingerprint_size, 64),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return one fingerprint per picture, (B, fingerprint_size)."""
        return self.summarise(self.look(images))

    def for_comparing(self, images: torch.Tensor) -> torch.Tensor:
        """Return 64 numbers of total length 1, used only to learn fingerprints."""
        return F.normalize(self.compare(self(images)), dim=1)

"""Change pictures at random, so that a network cannot learn them by heart."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def wobble(
    images: torch.Tensor,
    degrees: float,
    scale: tuple[float, float],
    shift: tuple[float, float],
) -> torch.Tensor:
    """Turn, resize and shift each picture by a small random amount.

    Args:
        images: Pictures, (B, C, H, W).
        degrees: Largest turn in either direction.
        scale: Smallest and largest size change.
        shift: Largest shift in x and y, in dots.
    """
    batch, _, height, width = images.shape
    device = images.device
    angle = torch.deg2rad((torch.rand(batch, device=device) * 2 - 1) * degrees)
    size = torch.empty(batch, device=device).uniform_(*scale)
    move_x = (torch.rand(batch, device=device) * 2 - 1) * shift[0] * 2 / width
    move_y = (torch.rand(batch, device=device) * 2 - 1) * shift[1] * 2 / height
    cosine, sine = torch.cos(angle) / size, torch.sin(angle) / size
    first_row = torch.stack([cosine, -sine * height / width, move_x], dim=1)
    second_row = torch.stack([sine * width / height, cosine, move_y], dim=1)
    rows = torch.stack([first_row, second_row], dim=1)
    grid = F.affine_grid(rows, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="zeros")


class PictureAugmenter:
    """Changes light, shadows and position at random, but never the animal itself.

    Pictures are never mirrored: a mark on the left side would become a mark on the
    right side, and that can be another animal.

    Args:
        strong_shadows: Also add a broad shadow along one side of the body.
    """

    def __init__(self, strong_shadows: bool) -> None:
        self._strong_shadows = strong_shadows

    def __call__(self, images: torch.Tensor, coverage: torch.Tensor) -> torch.Tensor:
        """Return changed pictures with the background removed.

        Args:
            images: Pictures with background, (B, 1, H, W).
            coverage: How much of each dot is animal, same shape.
        """
        outline = self._vary_outline(coverage)
        images = self._vary_light(images)
        if self._strong_shadows:
            images = self._add_side_shadow(images)
        return wobble(images * outline, degrees=20, scale=(0.85, 1.15), shift=(3, 2))

    @staticmethod
    def _draw_random(images: torch.Tensor, low: float, high: float) -> torch.Tensor:
        """Draw one random number per picture."""
        numbers = torch.empty(len(images), 1, 1, 1, device=images.device)
        return numbers.uniform_(low, high)

    def _vary_outline(self, coverage: torch.Tensor) -> torch.Tensor:
        """Make some outlines one dot smaller and some one dot larger."""
        outline = (coverage > 0.5).float()
        larger = F.max_pool2d(outline, 3, stride=1, padding=1)
        smaller = -F.max_pool2d(-outline, 3, stride=1, padding=1)
        choice = self._draw_random(coverage, 0, 1)
        changed = torch.where(choice > 0.75, larger, outline)
        return torch.where(choice < 0.25, smaller, changed)

    def _vary_light(self, images: torch.Tensor) -> torch.Tensor:
        """Change contrast and brightness, light one side more, and add noise."""
        batch, _, height, width = images.shape
        device = images.device
        down = torch.linspace(-1, 1, height, device=device).view(1, 1, height, 1)
        right = torch.linspace(-1, 1, width, device=device).view(1, 1, 1, width)
        strength_right, strength_down = (
            (0.5, 0.9) if self._strong_shadows else (0.25, 0.4)
        )
        slope_right = torch.randn(batch, 1, 1, 1, device=device) * strength_right
        slope_down = torch.randn(batch, 1, 1, 1, device=device) * strength_down
        contrast = self._draw_random(images, 0.75, 1.3)
        brightness = self._draw_random(images, -0.25, 0.25)
        noise = 0.1 * torch.randn_like(images)
        light = slope_right * right + slope_down * down
        return images * contrast + brightness + light + noise

    def _add_side_shadow(self, images: torch.Tensor) -> torch.Tensor:
        """Darken one long side of the body in half of the pictures.

        The shadow covers the whole length of the body, so it cannot be mistaken for
        a mark on the fur.
        """
        height = images.shape[2]
        down = torch.linspace(-height / 2, height / 2, height, device=images.device)
        side = torch.where(self._draw_random(images, 0, 1) < 0.5, -1.0, 1.0)
        start = self._draw_random(images, 3, 8)
        darkness = self._draw_random(images, 0, 1.5)
        is_used = (self._draw_random(images, 0, 1) < 0.5).float()
        edge = torch.sigmoid((side * down.view(1, 1, height, 1) - start) / 1.5)
        return images - is_used * darkness * edge

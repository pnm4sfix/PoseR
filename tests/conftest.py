"""Fixtures for all tests, and made-up data that tests of several folders use."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import zarr
from qtpy.QtWidgets import QMessageBox

from poser.core.schemas.identity import IdentityConfig

FRAME_STEP = 8  # video frames from one mask image to the next
SCALE = 2  # video pixels per mask pixel
MOMENTS = 40
HEIGHT, WIDTH = 100, 160  # mask pixels
LENGTH, THICKNESS = 38, 16  # of an animal, in mask pixels
# Training that is just long enough for these simple animals.
QUICK = replace(
    IdentityConfig(),
    heading_epochs=1,
    heading_pause=1,
    fingerprint_steps=15,
    pictures_per_batch=18,
    name_steps=20,
    name_batch=18,
    name_seeds=(11,),
    hint_moments=3,
)


@pytest.fixture(autouse=True)
def no_unexpected_message_box(monkeypatch) -> None:
    """Let a message box that a test does not expect fail the test.

    Nobody is there to click it away, so on GitHub a test would wait for hours.
    """

    def fail(_parent, title: str, text: str, *_buttons) -> None:
        raise AssertionError(f"Unexpected message box: {title}: {text}")

    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, fail)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_logreport(report):
    """Show stuck tests and errors around a test on the pull request like failures.

    The plugin that names failed tests there looks only at what a test itself does.
    """
    if report.failed:
        report.when = "call"
    return (yield)


@dataclass(frozen=True)
class Cage:
    """Three animals that run up and down, each in its own lane.

    Attributes:
        masks: Mask images, (MOMENTS, HEIGHT, WIDTH), with 1 to 3 for the animals.
        video_path: A video of the same animals, each with its own dark mark.
    """

    masks: np.ndarray
    video_path: Path


def _place(animal: int, frame: float) -> tuple[float, bool]:
    """Return where an animal is in its lane, in mask pixels, and if it runs right."""
    way = 2 * (WIDTH - LENGTH)
    walked = (frame * 0.6 + animal * 25) % way
    is_going_right = walked < way / 2
    x = walked if is_going_right else way - walked
    return LENGTH / 2 + x, is_going_right


def draw_animals(frame: float) -> tuple[np.ndarray, np.ndarray]:
    """Draw one video frame and the mask image that belongs to it."""
    image = np.full((HEIGHT * SCALE, WIDTH * SCALE), 60, np.uint8)
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for animal in range(3):
        x, is_going_right = _place(animal, frame)
        y = 17 + 33 * animal
        size = (LENGTH // 2, THICKNESS // 2)
        cv2.ellipse(mask, (round(x), y), size, 0, 0, 360, animal + 1, -1)
        center = round(x * SCALE), y * SCALE
        large = (size[0] * SCALE, size[1] * SCALE)
        cv2.ellipse(image, center, large, 0, 0, 360, 150, -1)
        forward = 1 if is_going_right else -1
        nose = center[0] + forward * LENGTH * SCALE // 2 - forward * 4, center[1]
        cv2.circle(image, nose, 6, 220, -1)
        # The first animal has a dark mark in front, the second at the back, the
        # third none.
        if animal < 2:
            along = forward * (14 if animal == 0 else -14)
            cv2.circle(image, (center[0] + along, center[1]), 9, 30, -1)
    return image, mask


@pytest.fixture(scope="session")
def cage(tmp_path_factory) -> Cage:
    frames = [draw_animals(frame) for frame in range(MOMENTS * FRAME_STEP)]
    path = tmp_path_factory.mktemp("cage") / "cage.zarr"
    zarr.save_array(str(path), np.stack([image for image, _ in frames]))
    masks = np.stack([mask for _, mask in frames[::FRAME_STEP]])
    return Cage(masks, path)

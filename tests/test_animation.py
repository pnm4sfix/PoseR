"""Tests for poser.animation."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib import pyplot as plt

from poser import animation

SKELETON = [(node, node + 1) for node in range(8)]


class _Clips:
    """Six made-up clips (C, T, V, M) of each behaviour."""

    def __init__(self, behaviours: int) -> None:
        self.labels = np.repeat(np.arange(behaviours), 6)
        shape = (len(self.labels), 3, 20, 9, 1)
        self.data = np.random.default_rng(0).normal(0, 25, shape).astype("float32")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        return self.data[index], self.labels[index]


@pytest.fixture(autouse=True)
def no_window_and_no_film(monkeypatch):
    """Draw off screen, and leave out the 20 frames that a notebook would show."""
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    monkeypatch.setattr(animation.FuncAnimation, "to_jshtml", lambda film: "")
    yield
    plt.close("all")
    plt.switch_backend(backend)


@pytest.mark.parametrize("behaviours", [1, 3])
def test_animate_kde_draws_every_behaviour(behaviours):
    # Only the first panel was ever drawn, and one behaviour was a TypeError.
    animator = animation.Animation(_Clips(behaviours), SKELETON)

    animator.animate_kde()
    animator.fig.canvas.draw()
    first = [len(panel.collections) for panel in animator.axes]
    animator.update_kde(5)

    assert first == [1] * behaviours
    assert [len(panel.collections) for panel in animator.axes] == [1] * behaviours


@pytest.mark.parametrize("clips", [1, 3])
def test_animate_starts_with_every_clip(clips):
    # Before the film was played only the first clip was there; one clip was a TypeError.
    animator = animation.Animation(_Clips(3), SKELETON, batch_size=clips)

    animator.animate()
    animator.fig.canvas.draw()

    # The body points and the lines between them.
    assert [len(panel.collections) for panel in animator.axes] == [2] * clips

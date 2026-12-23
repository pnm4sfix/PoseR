"""Tests for poser.core.bout_detection."""

from __future__ import annotations

import numpy as np
import pytest

from poser.core.bout_detection import (
    check_behaviour_confidence,
    egocentric_variance,
    manual_bout,
    orthogonal_variance,
)

V = 5
T = 400


@pytest.fixture
def confident() -> np.ndarray:
    """(V, T) confidence array, high everywhere."""
    return np.full((V, T), 0.95)


def test_confident_interior_bout_is_accepted(confident):
    assert check_behaviour_confidence(confident, 100, 140)


def test_low_confidence_bout_is_rejected():
    assert not check_behaviour_confidence(np.full((V, T), 0.3), 100, 140)


def test_bout_starting_before_frame_zero_is_still_checked(confident):
    # The detectors pad bouts outwards, so start can be negative. A negative
    # slice index used to read from the far end of the array and return an
    # empty window, rejecting a perfectly confident bout.
    assert check_behaviour_confidence(confident, -15, 25)


def test_bout_running_past_the_end_is_still_checked(confident):
    assert check_behaviour_confidence(confident, T - 10, T + 50)


def test_window_entirely_outside_the_recording_is_rejected(confident):
    assert not check_behaviour_confidence(confident, T + 100, T + 200)


def test_empty_window_is_rejected(confident):
    assert not check_behaviour_confidence(confident, 10, 10)


def test_none_confidence_accepts_the_bout():
    assert check_behaviour_confidence(None, 0, 10)


def test_one_dimensional_confidence_is_accepted():
    assert check_behaviour_confidence(np.full(T, 0.95), -5, 20)


def test_all_nan_window_is_rejected_without_warning(confident):
    with np.errstate(all="raise"):
        assert not check_behaviour_confidence(np.full((V, T), np.nan), 100, 140)


def test_threshold_is_inclusive(confident):
    exact = np.full((V, T), 0.8)
    assert check_behaviour_confidence(exact, 100, 140, confidence_threshold=0.8)
    assert not check_behaviour_confidence(exact, 100, 140, confidence_threshold=0.81)


# --- detectors ---------------------------------------------------------------


@pytest.fixture
def moving_points() -> np.ndarray:
    """(V*T, 3) points with body-relative motion and realistic jitter.

    The jitter is not decoration. orthogonal_variance derives its peak
    prominence from the median absolute deviation of the smoothed signal, and
    a perfectly flat baseline has a MAD of zero, which collapses the threshold
    and makes every result meaningless.
    """
    rng = np.random.default_rng(0)
    t = np.arange(T)
    x = np.zeros((V, T))
    y = np.zeros((V, T))
    x[0] = t * 0.05
    y[0] = np.sin(t / 50.0)
    for v in range(1, V):
        x[v] = x[0] - v * 2.0
        y[v] = y[0]
    for start in range(60, T - 60, 80):
        beat = np.sin(np.linspace(0, 4 * np.pi, 20)) * rng.uniform(2.0, 6.0)
        for v in range(1, V):
            y[v, start : start + 20] += beat * (v / V)
    x += rng.normal(0, 0.15, (V, T))
    y += rng.normal(0, 0.15, (V, T))
    return np.column_stack(
        [np.tile(np.arange(T, dtype=float), V), y.reshape(-1), x.reshape(-1)]
    )


@pytest.mark.parametrize("fps", [60, 25, 9, 2, 1])
def test_detectors_survive_low_frame_rates(moving_points, fps):
    # int(fps / 10) hits 0 below 10 fps, and gaussian_filter1d divides by
    # sigma squared, so this used to raise ZeroDivisionError.
    egocentric_variance(moving_points, 0, fps, V)
    orthogonal_variance(moving_points, 0, fps, V)


@pytest.mark.parametrize("detect", [orthogonal_variance, egocentric_variance])
def test_raising_amd_threshold_detects_fewer_bouts(moving_points, detect):
    counts = [
        len(detect(moving_points, 0, 25, V, amd_threshold=a)[0])
        for a in (0.5, 2.0, 8.0, 30.0)
    ]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[-1]


def test_egocentric_variance_uses_a_factor_of_7_unless_told_otherwise(moving_points):
    default, *_ = egocentric_variance(moving_points, 0, 25, V)
    assert default == egocentric_variance(moving_points, 0, 25, V, amd_threshold=7.0)[0]


def test_egocentric_bouts_do_not_depend_on_the_first_frame():
    # The threshold was the median rise above the first frame: about zero when the
    # recording starts at rest, and negative when it starts during a movement.
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 0.05, (2, V, T))
    beat = np.sin(np.arange(40) / 2) * np.arange(V)[:, None] * 6
    for start in (0, 150, 300):
        y[:, start : start + 40] += beat
    found = []
    for first in (0, 20, 60, 100):
        points = np.column_stack(
            [np.tile(np.arange(T - first), V), y[:, first:].ravel(), x[:, first:].ravel()]
        )
        bouts, *_ = egocentric_variance(points, 0, 25, V)
        found.append([(s + first, e + first) for s, e in bouts if s + first > 100])

    assert found == [[(128, 210), (278, 360)]] * 4


def test_orthogonal_variance_returns_the_threshold_it_used(moving_points):
    _, _, threshold, _ = orthogonal_variance(
        moving_points, 0, 25, V, amd_threshold=8.0
    )
    assert threshold > 0


# --- manual_bout --------------------------------------------------------------


def test_a_manual_bout_holds_frame_y_x_rows_and_a_stop_frame():
    # It held x, y and confidence, so training took the confidence for x.
    x = np.array([[10, 11, 12, 13], [20, 21, 22, 23]])  # 2 nodes, 4 frames
    pose = {"ind1": {"x": x, "y": x + 100, "ci": x / 100}}

    bout = manual_bout(1, 3, pose, "ind1")

    assert (bout["start"], bout["end"], bout["stop"]) == (1, 3, 3)
    # Frames count from the start of the bout, as in existing classification files.
    assert bout["coords"].tolist() == [
        [0, 111, 11],
        [1, 112, 12],
        [0, 121, 21],
        [1, 122, 22],
    ]
    assert bout["ci"].tolist() == [0.11, 0.12, 0.21, 0.22]

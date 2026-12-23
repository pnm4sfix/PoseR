"""Tests for poser._panels.helpers.points_manager."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from napari.components import ViewerModel

from poser._panels.helpers.points_manager import PointsLayerManager


def _records(caplog) -> list[logging.LogRecord]:
    """What points_manager logged, in order."""
    return [
        record
        for record in caplog.records
        if record.name == "poser._panels.helpers.points_manager"
    ]


def test_flushed_frames_become_points_of_the_napari_layer():
    # napari refused edge_width, and then these points in a layer made for [y, x] only.
    manager = PointsLayerManager(ViewerModel())
    layer = manager.add_individual("ind1", n_nodes=2, size=4, edge_width=0.5)

    manager.update_frame("ind1", 7, np.array([[10, 20], [30, 40]]))
    manager.flush()

    assert layer.data.tolist() == [[7, 20, 10], [7, 40, 30]]
    assert layer.size.tolist() == [4, 4]
    assert layer.border_width.tolist() == [0.5, 0.5]


def test_adding_an_individual_logs_its_new_layer(caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    manager = PointsLayerManager(ViewerModel())

    manager.add_individual("ind1", n_nodes=9)

    [added] = [record for record in _records(caplog) if record.levelno == logging.INFO]
    assert "pose_ind1" in added.getMessage()
    assert "9 nodes" in added.getMessage()


@pytest.mark.parametrize("method", ["flush", "clear_buffer"])
def test_flushing_or_clearing_an_unknown_individual_logs_a_warning(caplog, method):
    caplog.set_level(logging.DEBUG, logger="poser")
    manager = PointsLayerManager(ViewerModel())
    manager.add_individual("ind1", n_nodes=9)

    getattr(manager, method)("ind2")

    [warning] = [
        record for record in _records(caplog) if record.levelno == logging.WARNING
    ]
    assert "ind2" in warning.getMessage()
    assert "no layer registered" in warning.getMessage()


def test_a_layer_already_deleted_in_napari_is_logged_with_the_error(caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    viewer = ViewerModel()
    manager = PointsLayerManager(viewer)
    manager.add_individual("ind1", n_nodes=9)
    viewer.layers.clear()  # the user deleted the layer from napari's layer list

    manager.remove_individual("ind1")

    [failed] = [record for record in _records(caplog) if record.exc_info]
    assert failed.levelno == logging.DEBUG
    assert "ind1" in failed.getMessage()
    assert manager.keys() == []

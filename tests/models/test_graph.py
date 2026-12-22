"""Tests for poser.models.graph."""

from __future__ import annotations

import numpy as np
import pytest

from poser.models.graph import Graph
from poser.skeletons.loader import yaml_to_graph
from poser.skeletons.registry import get_skeleton


def test_a_layout_only_the_skeleton_registry_knows_is_built_from_its_edges():
    # poser skeleton list offers ntu_rgbd, but Graph knew only its own names.
    graph = Graph(layout="ntu_rgbd")

    np.testing.assert_array_equal(graph.A, yaml_to_graph(get_skeleton("ntu_rgbd")).A)


def test_an_unknown_layout_is_explained():
    with pytest.raises(ValueError, match="Unknown layout 'my_bird'.*poser skeleton list"):
        Graph(layout="my_bird")

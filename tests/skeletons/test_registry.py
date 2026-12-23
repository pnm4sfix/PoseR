"""Tests for poser.skeletons.registry."""

from __future__ import annotations

import numpy as np
import pytest

from poser.models.graph import Graph
from poser.skeletons.loader import yaml_to_graph
from poser.skeletons.registry import _SkeletonRegistry, get_skeleton


def test_openpose_yaml_has_the_18_openpose_joints():
    # The YAML used the 25-keypoint order cut to 18: mid_hip sat at index 8
    # and l_ear was missing, so indices 8 to 17 named the wrong joints.
    assert get_skeleton("openpose").node_names == [
        "nose",
        "neck",
        "r_shoulder",
        "r_elbow",
        "r_wrist",
        "l_shoulder",
        "l_elbow",
        "l_wrist",
        "r_hip",
        "r_knee",
        "r_ankle",
        "l_hip",
        "l_knee",
        "l_ankle",
        "r_eye",
        "l_eye",
        "r_ear",
        "l_ear",
    ]


def test_openpose_yaml_matches_graph_layout():
    from_yaml = yaml_to_graph(get_skeleton("openpose"))

    np.testing.assert_array_equal(from_yaml.A, Graph(layout="openpose").A)


def test_register_folder_finds_the_skeletons_of_a_project(tmp_path, caplog):
    fish = "name: {}\nnum_nodes: 3\nedges: [[0, 1], [1, {}]]\ncenter_node: 1"
    (tmp_path / "my_fish.yaml").write_text(fish.format("my_fish", 2))
    (tmp_path / "broken.yaml").write_text(fish.format("broken", 3))
    (tmp_path / "zebrafish.yaml").write_text(fish.format("zebrafish", 2))
    (tmp_path / "decoder_config.yaml").write_text("model: {layout: my_fish}")
    registry = _SkeletonRegistry()
    built_in = registry.list()

    registry.register_folder(tmp_path)

    assert registry.list() == sorted([*built_in, "my_fish"])
    assert registry.get("zebrafish").num_nodes == 9
    broken, renamed = caplog.messages
    assert "broken.yaml" in broken and "Edge 1 (1, 3)" in broken
    assert "zebrafish.yaml" in renamed and "Give yours another name" in renamed


def test_a_skeleton_can_have_a_number_as_its_name(tmp_path):
    # Names of numbers and of letters cannot be sorted together, so that one file
    # made every config of its folder unusable.
    (tmp_path / "mouse.yaml").write_text("name: 2024\nnum_nodes: 2\nedges: [[0, 1]]")
    registry = _SkeletonRegistry()

    registry.register_folder(tmp_path)

    assert "2024" in registry.list()


def test_a_skeleton_file_without_a_name_is_reported(tmp_path, caplog):
    (tmp_path / "mouse.yaml").write_text("name:\nnum_nodes: 2\nedges: [[0, 1]]")

    _SkeletonRegistry().register_folder(tmp_path)

    assert "non-empty name" in caplog.text


def test_a_second_file_with_the_same_skeleton_name_is_reported(tmp_path, caplog):
    # A copy kept as a backup replaced the skeleton without a word.
    fish = "name: my_fish\nnum_nodes: 3\nedges: {}"
    (tmp_path / "my_fish.yaml").write_text(fish.format("[[0, 1], [1, 2]]"))
    (tmp_path / "my_fish_old.yaml").write_text(fish.format("[[0, 2]]"))
    registry = _SkeletonRegistry()

    registry.register_folder(tmp_path)
    registry.register_folder(tmp_path)  # the same folder can be read again

    assert registry.get("my_fish").edges == [[0, 1], [1, 2]]
    assert len(caplog.messages) == 2
    assert "my_fish_old.yaml is not used" in caplog.messages[0]


def test_validate_yaml_returns_the_skeleton_without_registering_it(tmp_path, capsys):
    skeleton = tmp_path / "my_fish.yaml"
    skeleton.write_text("name: my_fish\nnum_nodes: 2\nedges: [[0, 1]]")
    registry = _SkeletonRegistry()

    checked = registry.validate_yaml(skeleton)

    assert (checked.name, checked.num_nodes) == ("my_fish", 2)
    assert "my_fish" not in registry.list()
    assert capsys.readouterr().out == ""  # what to say is up to the command


@pytest.mark.parametrize("content", ["", "num_nodes: 2", "name: my_fish", "- my_fish"])
def test_validate_yaml_names_the_lines_every_skeleton_needs(tmp_path, content):
    (tmp_path / "my_fish.yaml").write_text(content)

    with pytest.raises(ValueError, match="needs the lines name and num_nodes"):
        _SkeletonRegistry().validate_yaml(tmp_path / "my_fish.yaml")


def test_a_skeleton_can_have_a_name_in_any_language(tmp_path):
    path = tmp_path / "maus.yaml"
    path.write_bytes("{name: mäuse, num_nodes: 2, edges: [[0, 1]]}".encode("utf-8"))

    assert _SkeletonRegistry().validate_yaml(path).name == "mäuse"

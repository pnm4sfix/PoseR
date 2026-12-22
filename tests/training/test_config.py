"""Tests for poser.training.config."""

from __future__ import annotations

import pytest

from poser.training.config import AugmentationConfig, DataConfig, TrainingConfig


@pytest.mark.parametrize(
    ("data", "steps"),
    [
        ({}, ["center", "align", "pad"]),
        ({"align_data": False}, ["center", "pad"]),
        ({"center_data": False}, ["align", "pad"]),
        ({"transforms": ["center", "pad_flip"]}, ["center", "pad_flip"]),
        # T2 is the length the model is given, so clips are padded in any case.
        ({"transforms": ["center"]}, ["center", "pad"]),
    ],
)
def test_steps_follow_the_transforms_and_the_switches(data, steps):
    assert DataConfig(**data).steps == steps


@pytest.mark.parametrize(
    "old_config",
    [
        "layout: zebrafish\ncenter: 5",
        "data_cfg: {center: 5}",
        # Without a centre node the animals were not centred at all.
        "layout: zebrafish",
        "data_cfg: {T: 10}",
        "layout: zebrafish\ntransform: [center, align, pad]",
        "data_cfg: {T: 10}\ntrain_cfg: {transform: [center, align, pad]}",
    ],
)
def test_an_old_config_gets_the_usual_steps(tmp_path, old_config):
    (tmp_path / "decoder_config.yml").write_text(old_config)

    config = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml")

    assert config.data.steps == ["center", "align", "pad"]


@pytest.mark.parametrize("old_config", ["layout: zebrafish\nT2: 300", "data_cfg: {T2: 300}"])
def test_an_old_config_sets_only_what_it_names(tmp_path, old_config):
    # Its made-up 25 fps went before the frame rate that the decoder stores.
    (tmp_path / "decoder_config.yml").write_text(old_config)

    data = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml").data

    assert (data.fps, data.T, data.T2) == (25, 100, 300)
    assert data.model_fields_set & {"fps", "T", "T2"} == {"T2"}


@pytest.mark.parametrize(
    ("layout", "data", "nodes"),
    [
        ("zebrafish", {}, (5, 0)),
        ("ntu_rgbd", {}, (20, 3)),
        ("zebrafish", {"center_node": 4}, (4, 0)),
        ("zebrafish", {"head_node": 1}, (0, 1)),
        ("auto", {}, (0, 0)),
    ],
)
def test_a_named_layout_supplies_the_nodes_nobody_set(layout, data, nodes):
    config = TrainingConfig(model={"layout": layout}, data=data)

    assert (config.data.center_node, config.data.head_node) == nodes


@pytest.mark.parametrize(
    ("old_config", "nodes"),
    [
        ("layout: zebrafish", (5, 0)),
        ("data_cfg: {T: 10}\ntrain_cfg: {graph_layout_name: zebrafish}", (5, 0)),
        ("layout: zebrafish\ncenter: 4\nhead: 1", (4, 1)),
        # The names that the warning about alignment tells the user to set.
        ("layout: auto\ncenter_node: 4\nhead_node: 1", (4, 1)),
        ("data_cfg: {center_node: 4, head_node: 1}", (4, 1)),
    ],
)
def test_an_old_config_gets_its_nodes_in_the_same_way(tmp_path, old_config, nodes):
    (tmp_path / "decoder_config.yml").write_text(old_config)

    config = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml")

    assert (config.data.center_node, config.data.head_node) == nodes


def test_a_skeleton_file_next_to_the_config_can_be_its_layout(tmp_path):
    (tmp_path / "my_worm.yaml").write_text(
        "name: my_worm\nnum_nodes: 3\nedges: [[0, 1], [1, 2]]\n"
        "center_node: 1\nhead_node: 2"
    )
    (tmp_path / "decoder_config.yml").write_text("model: {layout: my_worm}")

    data = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml").data

    assert (data.center_node, data.head_node) == (1, 2)


def test_an_old_config_with_augmentation_is_augmented_as_before(tmp_path):
    (tmp_path / "decoder_config.yml").write_text("data_cfg: {augmentation: true}")

    config = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml")

    assert config.augmentation == AugmentationConfig()


@pytest.mark.parametrize("weight", [0.0, -1.0])
def test_a_class_weight_that_is_not_above_zero_is_refused(weight):
    # A batch of only that class has no loss, and one step with it ruins every weight.
    with pytest.raises(ValueError, match="greater than 0"):
        TrainingConfig(trainer={"class_weights": [weight, 1.0]})


@pytest.mark.parametrize("denominator", [100.0, 26.0])
def test_a_window_too_short_to_train_on_is_refused(denominator):
    with pytest.raises(ValueError, match="fps is 25 and denominator is"):
        DataConfig(T_method="window", fps=25, denominator=denominator)


def test_the_shortest_window_is_accepted():
    assert DataConfig(T_method="window", fps=25, denominator=25.0).T == 2


@pytest.mark.parametrize("config", ["{}", "layout: zebrafish", "data_cfg: {fps: 30}"])
def test_no_body_point_is_left_out_unless_the_config_says_so(tmp_path, config):
    # Files without a threshold have always been trained on and decoded in full.
    (tmp_path / "decoder_config.yml").write_text(config)

    data = TrainingConfig.from_yaml(tmp_path / "decoder_config.yml").data

    assert data.confidence_threshold == 0


def test_a_config_that_asks_for_interpolation_is_told_to_use_pad(tmp_path):
    # It was accepted and gave the same clips as "pad".
    (tmp_path / "decoder_config.yml").write_text("data: {T_method: interpolate}")

    with pytest.raises(ValueError, match="Set T_method to \"pad\""):
        TrainingConfig.from_yaml(tmp_path / "decoder_config.yml")

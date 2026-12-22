"""Tests for poser.training.data_prep."""

from __future__ import annotations

import json

import numpy as np
import pytest
import tables as tb
import torch
from torch.utils.data import WeightedRandomSampler

from poser.core.bout_detection import manual_bout
from poser.core.frame_export import save_frame_as_classification
from poser.core.io import save_to_h5
from poser.models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from poser.training import data_prep
from poser.training.config import TrainingConfig
from poser.training.data_prep import prepare_dataset

NAMES = {0: "swim", 1: "turn"}
V = 5
T = 10
CENTER_NODE = 3
HEAD_NODE = 2
WINDOW = 20


class Behaviour(tb.IsDescription):
    """The label table of a classification .h5, mirroring _widget.Behaviour."""

    number = tb.Int32Col()
    classification = tb.StringCol(16)
    n_nodes = tb.Int32Col()
    start = tb.Int32Col()
    stop = tb.Int32Col()


@pytest.fixture
def classification_h5(tmp_path) -> str:
    """A classification .h5 with one swim and one turn bout, T frames of V nodes."""
    rng = np.random.default_rng(20260916)
    bouts = {
        behaviour: {
            "classification": name,
            "coords": rng.normal(5, 1, (V * T, 3)),
            "ci": np.full(V * T, 0.9),
            "start": behaviour * 25,
            "stop": behaviour * 25 + T,
        }
        for behaviour, name in NAMES.items()
    }
    return save_to_h5({1: bouts}, tmp_path / "rec.avi", V, Behaviour)


def _hdf5_bouts(path: str, **data) -> np.ndarray:
    """The (N, C, T, V, M) bouts prepare_dataset builds from an HDF5 file."""
    config = TrainingConfig(
        data={"T": T, "T2": T, **data},
        model={"num_nodes": V},
        behaviour_schema={"labels": NAMES},
    )
    _, val_loader = prepare_dataset([path], config)
    bouts = val_loader.dataset.dataset
    return np.stack([bouts[i][0].numpy() for i in range(len(bouts))])


@pytest.fixture
def named_bouts(monkeypatch) -> None:
    """Six bouts named turn, swim, turn, ... with the HDF5 reading stubbed out."""
    names = np.array(["turn", "swim"] * 3)
    monkeypatch.setattr(data_prep, "read_classification_h5", lambda path: {1: {}})
    monkeypatch.setattr(
        data_prep,
        "classification_data_to_bouts",
        lambda data, **kwargs: (np.zeros((6, 3, 8, 4, 1)), names),
    )


def test_hdf5_behaviour_names_map_to_schema_indices(named_bouts):
    # The names went straight to PoseDataset, which casts labels to int64,
    # so a file labelled with behaviour names failed before training started.
    config = TrainingConfig(behaviour_schema={"labels": NAMES})

    train_loader, _ = prepare_dataset(["bouts.h5"], config)

    labels = train_loader.dataset.dataset.labels
    assert labels.dtype == np.int64
    assert labels.tolist() == [1, 0, 1, 0, 1, 0]


def test_hdf5_behaviour_name_missing_from_schema_is_rejected(named_bouts):
    config = TrainingConfig(behaviour_schema={"labels": {0: "swim"}})

    with pytest.raises(ValueError, match=r"\['turn'\].*behaviour_schema"):
        prepare_dataset(["bouts.h5"], config)


def test_hdf5_bouts_are_centred_on_the_configured_node(classification_h5):
    # The on/off flag center_data was passed where a node index is expected,
    # which raised ValueError for every HDF5 file.
    bouts = _hdf5_bouts(
        classification_h5, center_data=True, center_node=CENTER_NODE, align_data=False
    )
    assert np.abs(bouts[:, 0:2, :, CENTER_NODE]).max() == 0
    assert np.abs(bouts[:, 0:2, :, 0]).max() > 0


def test_hdf5_bouts_are_not_centred_when_centring_is_off(classification_h5):
    bouts = _hdf5_bouts(
        classification_h5, center_data=False, center_node=CENTER_NODE, align_data=False
    )
    assert np.abs(bouts[:, 0:2, :, CENTER_NODE]).min() > 0


def test_hdf5_bouts_are_aligned_on_the_configured_head_node(classification_h5):
    bouts = _hdf5_bouts(
        classification_h5,
        center_data=True,
        center_node=CENTER_NODE,
        align_data=True,
        head_node=HEAD_NODE,
    )
    # Alignment turns the head node to point straight up at frame 0.
    assert bouts[:, 0, 0, HEAD_NODE, 0] == pytest.approx(0, abs=1e-5)
    assert (bouts[:, 1, 0, HEAD_NODE, 0] > 0).all()


def test_hdf5_bouts_use_the_node_count_stored_in_the_file(classification_h5):
    # config.model.num_nodes is only a default. The flat coords were reshaped
    # with it, which fails or mixes nodes and frames for any other skeleton.
    config = TrainingConfig(
        data={"T": T, "T2": T}, behaviour_schema={"labels": NAMES}
    )
    assert config.model.num_nodes != V

    train_loader, _ = prepare_dataset([classification_h5], config)

    assert train_loader.dataset.dataset.data.shape == (2, 3, T, V, 1)
    assert config.model.num_nodes == V


def test_manual_bouts_saved_to_h5_reach_training_with_their_coordinates(tmp_path):
    rng = np.random.default_rng(20261222)
    x, y = rng.normal(500, 50, (2, V, 100))
    pose = {"ind1": {"x": x, "y": y, "ci": np.full((V, 100), 0.9)}}
    bouts = {}
    for number, start in enumerate([20, 60]):
        bouts[number] = manual_bout(start, start + T, pose, "ind1")
        bouts[number]["classification"] = NAMES[number]
    path = save_to_h5({"ind1": bouts}, tmp_path / "rec.avi", V, Behaviour)

    data = _hdf5_bouts(path, center_data=False, align_data=False)

    for bout, start in zip(data[..., 0], [20, 60]):  # each (C, T, V)
        np.testing.assert_allclose(bout[0], x[:, start : start + T].T)
        np.testing.assert_allclose(bout[1], -y[:, start : start + T].T)  # mirrored
        np.testing.assert_allclose(bout[2], 0.9)


@pytest.fixture
def pose_npy(tmp_path):
    """One continuous recording, (C, T_total, V, M), with its per-frame labels."""
    rng = np.random.default_rng(20261111)
    pose = rng.normal(0, 1, (3, 200, V, 1))
    pose[2] = 0.9
    np.save(tmp_path / "rec_pose.npy", pose)
    np.save(tmp_path / "rec_labels.npy", rng.integers(0, 2, 200))
    return tmp_path / "rec_pose.npy"


def test_validation_inputs_are_the_same_on_every_pass(pose_npy):
    # Validation shared the training datasets, so every read was randomly
    # rotated, jittered and scaled and an unchanged model scored differently.
    config = TrainingConfig(data={"T": WINDOW, "T2": WINDOW})
    _, val_loader = prepare_dataset([pose_npy], config)

    first = torch.cat([x for x, _ in val_loader])
    second = torch.cat([x for x, _ in val_loader])

    assert torch.equal(first, second)


def test_training_inputs_are_still_augmented(pose_npy):
    config = TrainingConfig(data={"T": WINDOW, "T2": WINDOW})
    train_loader, _ = prepare_dataset([pose_npy], config)
    train_ds = train_loader.dataset

    assert not torch.equal(train_ds[0][0], train_ds[0][0])


def test_augmentation_strengths_of_the_config_reach_the_training_clips(pose_npy):
    # Whatever the config said, clips were turned by 30 degrees, shifted by 2
    # pixels and scaled by 0 to 3.
    config = TrainingConfig(
        data={"T": WINDOW, "T2": WINDOW},
        augmentation={
            "rotate_max_deg": 0,
            "jitter_sigma": 0,
            "scale_range": (2, 2),
            "shear": True,
            "shear_max": 0,
        },
    )
    train_loader, val_loader = prepare_dataset([pose_npy], config)
    train_clip, _ = train_loader.dataset.dataset[50]
    clip, _ = val_loader.dataset.dataset[50]

    np.testing.assert_allclose(train_clip[:2], 2 * clip[:2], rtol=1e-6)


def test_hdf5_training_bouts_are_augmented(classification_h5):
    # PoseDataset augments inside its transform branch, and the HDF5 dataset
    # was built without a transform list, so the switches did nothing for it.
    config = TrainingConfig(
        data={"T": T, "T2": T},
        model={"num_nodes": V},
        behaviour_schema={"labels": NAMES},
    )
    train_loader, val_loader = prepare_dataset([classification_h5], config)
    train_ds, val_ds = train_loader.dataset, val_loader.dataset

    assert not torch.equal(train_ds[0][0], train_ds[0][0])
    assert torch.equal(val_ds[0][0], val_ds[0][0])


def _clips_from_both_formats(
    tmp_path, uncertain: float = 0.9, **data
) -> tuple[torch.Tensor, torch.Tensor]:
    """One clip as prepared from a recording, and the same clip from a bout file.

    Args:
        uncertain: The confidence of one point in one frame. The others have 0.9.
    """
    rng = np.random.default_rng(20261222)
    x, y = rng.normal(300, 20, (2, V, T))
    ci = np.full((V, T), 0.9)
    ci[1, 4] = uncertain
    np.save(tmp_path / "rec_pose.npy", np.stack([x, y, ci]).swapaxes(1, 2)[..., None])
    np.save(tmp_path / "rec_labels.npy", np.ones(T, dtype=int))
    frames = np.tile(np.arange(T), (V, 1))
    bout = {
        "classification": "turn",
        "coords": np.stack([frames, y, x], axis=-1).reshape(-1, 3),
        "ci": ci.ravel(),
        "start": 0,
        "stop": T,
    }
    bouts = save_to_h5({1: {1: bout}}, tmp_path / "rec.avi", V, Behaviour)
    config = TrainingConfig(
        data={"T": T, "T2": T, "center_node": CENTER_NODE, **data},
        behaviour_schema={"labels": NAMES},
    )

    _, val_loader = prepare_dataset([tmp_path / "rec_pose.npy", bouts], config)
    clips = val_loader.dataset.dataset  # T frame-by-frame clips, then the bout
    return clips[T // 2][0], clips[T][0]


def test_the_same_clip_looks_the_same_from_both_file_formats(tmp_path):
    # Recordings were trained as filmed and bouts with y flipped, so a left turn
    # in one format was a right turn in the other.
    from_recording, from_bout = _clips_from_both_formats(tmp_path)

    np.testing.assert_allclose(from_recording, from_bout, atol=1e-3)


@pytest.mark.parametrize(
    "data",
    [
        {"align_data": False},
        {"center_data": False},
        {"transforms": ["center", "pad"]},
        {"transforms": ["flipy", "center", "align"]},
        {"transforms": ["center", "align", "pad_flip"], "T2": 4 * T},
    ],
)
def test_both_file_formats_follow_the_same_settings(tmp_path, data):
    # align_data and center_data did nothing for recordings, transforms did
    # nothing for bouts.
    from_recording, from_bout = _clips_from_both_formats(tmp_path, **data)

    np.testing.assert_allclose(from_recording, from_bout, atol=1e-3)


@pytest.mark.parametrize("channels", [2, 3])
def test_points_below_the_confidence_threshold_are_trained_as_missing(
    tmp_path, channels
):
    data = {"center_data": False, "align_data": False, "C": channels}
    # The confidence is 0.9 everywhere except for one point.
    kept = _clips_from_both_formats(tmp_path, uncertain=0.3, **data)
    masked = _clips_from_both_formats(
        tmp_path, uncertain=0.3, confidence_threshold=0.5, **data
    )

    for before, after in zip(kept, masked):
        assert (before[:2] == 0).sum() == 0
        assert (after[:2] == 0).sum() == 2  # x and y of that point


def test_a_recording_of_whole_numbers_can_have_a_confidence_threshold(pose_npy):
    # Whole numbers cannot be marked as missing, which stopped the training.
    np.save(pose_npy, np.ones((3, 200, V, 1), dtype=np.int16))
    config = TrainingConfig(
        data={"T": WINDOW, "T2": WINDOW, "confidence_threshold": 0.5}
    )

    _, val_loader = prepare_dataset([pose_npy], config)

    assert len(val_loader.dataset.dataset) == 200


def test_recordings_are_not_aligned_when_alignment_is_off(tmp_path):
    aligned, _ = _clips_from_both_formats(tmp_path)
    (tmp_path / "rec.avi_classification.h5").unlink()
    as_filmed, _ = _clips_from_both_formats(tmp_path, align_data=False)

    # Alignment turns the head node to point straight up in the first frame.
    assert abs(aligned[0, 0, 0, 0]) < 1e-3
    assert abs(as_filmed[0, 0, 0, 0]) > 1


@pytest.mark.parametrize(
    ("data", "warned"),
    [
        ({}, True),
        ({"center_node": 3}, False),
        ({"align_data": False}, False),
        # Not centred, an animal is turned by where it is in the image.
        ({"center_data": False}, False),
    ],
)
def test_alignment_without_a_direction_is_reported(pose_npy, caplog, data, warned):
    # Without two different nodes there is no direction to turn an animal by, and
    # nothing said that alignment was skipped.
    config = TrainingConfig(data={"T": WINDOW, "T2": WINDOW, **data})

    prepare_dataset([pose_npy], config)

    assert ("center_node" in caplog.text) == warned


def test_validation_without_a_labelled_frame_is_refused(pose_npy):
    # Training stopped after the first epoch, because it had no validation loss.
    labels = np.full(200, -1)
    labels[8:12] = 1
    np.save(pose_npy.with_name("rec_labels.npy"), labels)
    config = TrainingConfig(data={"T": WINDOW, "T2": WINDOW})

    with pytest.raises(ValueError, match="raise val_split"):
        prepare_dataset([pose_npy], config)


@pytest.mark.parametrize("class_weights", [None, [1.0, 5.0]])
@pytest.mark.parametrize("balanced", [True, False])
def test_only_its_own_switch_turns_the_balanced_sampler_off(
    pose_npy, balanced, class_weights
):
    # Setting class_weights turned it off without a word.
    config = TrainingConfig(
        data={"T": WINDOW, "T2": WINDOW},
        trainer={"weighted_random_sampler": balanced, "class_weights": class_weights},
    )

    train_loader, _ = prepare_dataset([pose_npy], config)

    assert isinstance(train_loader.sampler, WeightedRandomSampler) == balanced


def _labelled_recording(folder, stem: str, labels: list[int], names=None):
    """Save 10 frames per label as the Annotation panel does; returns the pose file."""
    labels = np.repeat(labels, 10)
    pose = np.random.default_rng(20261222).normal(300, 20, (3, len(labels), V, 1))
    np.save(folder / f"{stem}_pose.npy", pose)
    np.save(folder / f"{stem}_labels.npy", labels)
    if names is not None:
        (folder / f"{stem}_schema.json").write_text(json.dumps(names))
    return folder / f"{stem}_pose.npy"


def _trained_labels(files: list, config: TrainingConfig) -> list[list[int]]:
    """The class of every tenth frame of each file, as training sees them."""
    _, val_loader = prepare_dataset(files, config)
    recordings = val_loader.dataset.dataset.datasets
    return [recording.labels[::10].tolist() for recording in recordings]


def test_recordings_are_matched_by_the_names_of_their_behaviours(tmp_path):
    # Labels were used as they are, so swim and turn were mixed when two sessions
    # had added them in a different order.
    first = _labelled_recording(
        tmp_path, "a", [0, 1, 2, -1], {"0": "other", "1": "swim", "2": "turn"}
    )
    second = _labelled_recording(
        tmp_path, "b", [0, 1, 2, 3], {"0": "other", "1": "turn", "2": "swim", "3": "rest"}
    )
    config = TrainingConfig(data={"T": T, "T2": T})

    labels = _trained_labels([first, second], config)

    assert labels == [[0, 1, 2, -1], [0, 2, 1, 3]]
    assert config.behaviour_schema.labels == {0: "other", 1: "swim", 2: "turn", 3: "rest"}
    assert config.model.num_class == 4


def test_the_numbers_in_the_config_win_over_those_of_the_recordings(tmp_path):
    names = {"0": "other", "1": "behaviour_1", "3": "swim", "4": "turn"}
    first = _labelled_recording(tmp_path, "a", [0, 3, 4], names)
    second = _labelled_recording(tmp_path, "b", [4, 3], names)
    config = TrainingConfig(
        data={"T": T, "T2": T},
        model={"num_class": 3},
        behaviour_schema={"labels": {0: "other", 1: "turn", 2: "swim", 3: "rest"}},
    )

    # No frame is labelled behaviour_1, so the config does not have to list it.
    # No frame is labelled rest either, so it needs no class.
    assert _trained_labels([first, second], config) == [[0, 2, 1], [1, 2]]
    assert config.model.num_class == 3


def test_a_behaviour_the_config_does_not_list_is_rejected(tmp_path):
    recording = _labelled_recording(tmp_path, "a", [0, 1], {"0": "other", "1": "rest"})
    config = TrainingConfig(behaviour_schema={"labels": {0: "other", 1: "swim"}})

    with pytest.raises(ValueError, match=r"a_pose.npy.*\['rest'\].*behaviour_schema"):
        prepare_dataset([recording], config)


def test_a_recording_without_names_keeps_its_numbers_with_a_warning(tmp_path, caplog):
    named = _labelled_recording(tmp_path, "a", [2, 1], {"1": "swim", "2": "turn"})
    nameless = _labelled_recording(tmp_path, "b", [1, 2])
    config = TrainingConfig(data={"T": T, "T2": T})

    assert _trained_labels([named, nameless], config) == [[2, 1], [1, 2]]
    assert "b_pose.npy has no names" in caplog.text


def test_recordings_without_any_names_are_trained_by_number(tmp_path, caplog):
    files = [_labelled_recording(tmp_path, stem, [0, 1]) for stem in "ab"]
    config = TrainingConfig(data={"T": T, "T2": T})

    assert _trained_labels(files, config) == [[0, 1], [0, 1]]
    assert config.behaviour_schema.labels == {}
    assert "names" not in caplog.text


@pytest.mark.parametrize("layout", ["auto", "zebrafish"])
@pytest.mark.parametrize(
    ("data", "model"), [({"C": 2}, {"in_channels": 2}), ({"C": 2}, {}), ({}, {"in_channels": 2})]
)
def test_a_decoder_can_be_trained_on_x_and_y_only(tmp_path, layout, data, model):
    # Recordings always reached the network with their confidence, which stopped
    # training, or was used in spite of the config when the layout was "auto".
    pose = np.random.default_rng(20261222).normal(300, 20, (3, 40, 9, 1))
    np.save(tmp_path / "rec_pose.npy", pose)
    np.save(tmp_path / "rec_labels.npy", np.arange(40) % 2)
    config = TrainingConfig(
        data={"T": T, "T2": T, **data}, model={"layout": layout, **model}
    )

    train_loader, _ = prepare_dataset([tmp_path / "rec_pose.npy"], config)

    batch, _ = next(iter(train_loader))
    assert batch.shape[1] == 2
    assert ST_GCN_18.from_training_config(config)(batch).shape == (len(batch), 2)


def test_bouts_can_be_trained_on_x_and_y_only_with_a_named_skeleton(classification_h5):
    # C alone cut the bouts, but the network still expected the confidence.
    config = TrainingConfig(
        data={"T": T, "T2": T, "C": 2}, behaviour_schema={"labels": NAMES}
    )
    config.model.layout = "zebrafish"

    train_loader, _ = prepare_dataset([classification_h5], config)

    assert train_loader.dataset.dataset.data.shape[1] == 2
    assert config.model.in_channels == 2


def test_bouts_of_a_class_to_ignore_are_left_out(classification_h5):
    config = TrainingConfig(
        data={"T": T, "T2": T, "labels_to_ignore": ["turn"]},
        behaviour_schema={"labels": {0: "swim"}},
    )

    _, val_loader = prepare_dataset([classification_h5], config)

    assert val_loader.dataset.labels.tolist() == [0]  # the only swim bout


def test_frames_of_a_class_to_ignore_count_as_unlabelled(tmp_path):
    names = {"0": "other", "1": "swim", "2": "unclassified"}
    first = _labelled_recording(tmp_path, "a", [0, 2, 1], names)
    second = _labelled_recording(tmp_path, "b", [2, 1], names)
    config = TrainingConfig(
        data={"T": T, "T2": T, "labels_to_ignore": ["unclassified"]},
        behaviour_schema={"labels": {0: "other", 1: "swim"}},
    )

    assert _trained_labels([first, second], config) == [[0, -1, 1], [-1, 1]]
    assert config.model.num_class == 2


def test_a_class_to_ignore_is_found_by_its_number_in_recordings_without_names(tmp_path):
    files = [_labelled_recording(tmp_path, stem, [0, 2, 1]) for stem in "ab"]
    config = TrainingConfig(
        data={"T": T, "T2": T, "labels_to_ignore": ["unclassified"]},
        behaviour_schema={"labels": {0: "other", 1: "swim", 2: "unclassified"}},
    )

    assert _trained_labels(files, config) == [[0, -1, 1], [0, -1, 1]]
    assert config.model.num_class == 2


def test_training_on_one_channel_is_refused(classification_h5):
    # A published config says so: its decoder was trained on angles, not on poses.
    config = TrainingConfig(data={"C": 1}, behaviour_schema={"labels": NAMES})

    with pytest.raises(ValueError, match="needs x and y"):
        prepare_dataset([classification_h5], config)


def test_a_saved_frame_is_trained_as_a_clip_that_stands_still(tmp_path):
    # Nothing could read the file that Save Current Frame writes.
    x, y, ci = np.random.default_rng(20261222).normal(300, 20, (3, V, 8))
    coords = {"ind1": {"x": x, "y": y, "ci": ci}}
    for frame, label in ((3, 1), (5, 4), (7, 6)):
        frames = save_frame_as_classification(
            coords, "ind1", frame, label, "fish.h5", str(tmp_path)
        )
    # The same pose in a recording where the animal never moves.
    still = np.stack([x, y, ci])[:, :, [3]].repeat(T, axis=2)
    np.save(tmp_path / "still_pose.npy", still.swapaxes(1, 2)[..., None])
    np.save(tmp_path / "still_labels.npy", np.ones(T, dtype=int))
    config = TrainingConfig(
        data={
            "T": T,
            "T2": 2 * T,
            "center_node": CENTER_NODE,
            "labels_to_ignore": ["unclassified"],
        },
        behaviour_schema={"labels": {1: "swim", 4: "turn", 6: "unclassified"}},
    )

    _, val_loader = prepare_dataset([frames, tmp_path / "still_pose.npy"], config)

    clips = val_loader.dataset.dataset
    # As the user typed them, except for the class to ignore.
    assert [int(clips[i][1]) for i in (0, 1, 2)] == [1, 4, -1]
    assert clips[0][0].shape == (3, 2 * T, V, 1)
    torch.testing.assert_close(clips[0][0], clips[3][0])
    assert config.model.num_class == 5
    assert config.model.num_nodes == V


def test_the_confidence_threshold_leaves_points_of_saved_frames_out(tmp_path):
    x, y = np.random.default_rng(20261222).normal(300, 20, (2, V, 1))
    ci = np.linspace(0.1, 0.9, V)[:, None]
    coords = {"ind1": {"x": x, "y": y, "ci": ci}}
    for label in (0, 1):
        frames = save_frame_as_classification(
            coords, "ind1", 0, label, f"fish{label}.h5", str(tmp_path)
        )
    config = TrainingConfig(
        data={"T2": T, "center_data": False, "confidence_threshold": 0.5}
    )

    _, val_loader = prepare_dataset([frames], config)

    clip = val_loader.dataset.dataset[0][0]
    missing = (clip[:2] == 0).all(dim=0)[0, :, 0]
    assert missing.tolist() == (ci[:, 0] < 0.5).tolist()


def test_an_h5_file_without_labelled_poses_is_skipped_with_a_message(tmp_path, caplog):
    tb.open_file(str(tmp_path / "empty.h5"), "w").close()

    with pytest.raises(ValueError, match="No valid data found"):
        prepare_dataset([tmp_path / "empty.h5"], TrainingConfig())

    assert "empty.h5" in caplog.text

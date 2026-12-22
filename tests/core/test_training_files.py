"""Tests for poser.core.training_files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from poser.core.io import save_coords_as
from poser.core.session import SessionEntry
from poser.core.training_files import plan_training_files, save_planned_files

NAMES = {0: "other", 1: "swim"}


def _coords(**animals: float) -> dict:
    """Poses of 10 frames and 3 body points, each animal at one place."""
    return {
        name: {key: np.full((3, 10), at) for key in ("x", "y", "ci")}  # (V, T)
        for name, at in animals.items()
    }


def _entry(path: Path, *bouts: dict, **animals: float) -> SessionEntry:
    return SessionEntry(str(path), coords_data=_coords(**animals), bouts=list(bouts))


def test_labelled_bouts_of_a_session_become_training_files(tmp_path):
    # As after Load Session, the poses are only in the file.
    save_coords_as(_coords(ind1=1.0, ind2=2.0), tmp_path / "fish.h5")
    fish = _entry(
        tmp_path / "fish.h5",
        {"start": 2, "end": 5, "label": 1, "individual": "ind2"},
        {"start": 6, "end": 8, "individual": "ind2"},
        {"start": 6, "end": 8, "individual": "ind1"},  # not labelled, so left out
    )

    plan = plan_training_files([fish])
    files = save_planned_files(plan, NAMES, tmp_path)

    assert files == [tmp_path / "fish_pose.npy"]
    assert plan.left_out == []
    pose = np.load(files[0])
    assert pose.shape == (3, 10, 3, 1)  # (C, T, V, M)
    assert np.unique(pose).tolist() == [2.0]
    labels = np.load(tmp_path / "fish_labels.npy")
    assert labels.tolist() == [0, 0, 1, 1, 1, 0, -1, -1, 0, 0]
    schema = json.loads((tmp_path / "fish_schema.json").read_text())
    assert schema == {"0": "other", "1": "swim"}


def test_every_labelled_animal_has_files_of_its_own_name(tmp_path):
    bout = {"start": 2, "end": 5, "label": 1}
    both = [{**bout, "individual": "a"}, {**bout, "individual": "b"}]
    entries = [
        _entry(tmp_path / "monday" / "fish.h5", *both, a=1.0, b=2.0),
        _entry(tmp_path / "tuesday" / "fish.h5", *both, a=3.0, b=4.0),
        _entry(tmp_path / "x" / "tuesday" / "fish.h5", *both, a=5.0, b=6.0),
    ]

    files = save_planned_files(plan_training_files(entries), NAMES, tmp_path)

    # Without the folder, tuesday would replace monday.
    assert [file.name for file in files] == [
        "fish_a_pose.npy",
        "fish_b_pose.npy",
        "tuesday_fish_a_pose.npy",
        "tuesday_fish_b_pose.npy",
        "tuesday_fish_2_a_pose.npy",
        "tuesday_fish_2_b_pose.npy",
    ]
    assert [np.load(file)[0, 0, 0, 0] for file in files] == [1, 2, 3, 4, 5, 6]


def test_an_animal_can_have_a_name_that_no_file_can_have(tmp_path):
    bout = {"start": 2, "end": 5, "label": 1}
    both = [{**bout, "individual": name} for name in ("male/1", "female:2")]
    fish = _entry(tmp_path / "fish.h5", *both, **{"male/1": 1.0, "female:2": 2.0})

    files = save_planned_files(plan_training_files([fish]), NAMES, tmp_path)

    names = [file.name for file in files]
    assert names == ["fish_male_1_pose.npy", "fish_female_2_pose.npy"]
    assert [np.load(file)[0, 0, 0, 0] for file in files] == [1, 2]


def test_names_that_differ_only_in_case_do_not_share_a_file(tmp_path):
    bout = {"start": 2, "end": 5, "label": 1}
    entries = [
        _entry(tmp_path / "monday" / "Fish.h5", bout, ind1=1.0),
        _entry(tmp_path / "tuesday" / "fish.h5", bout, ind1=2.0),
    ]

    files = save_planned_files(plan_training_files(entries), NAMES, tmp_path)

    assert [file.name for file in files] == ["Fish_pose.npy", "tuesday_fish_pose.npy"]
    assert [np.load(file)[0, 0, 0, 0] for file in files] == [1, 2]


def test_recordings_that_cannot_be_used_are_named_with_the_reason(tmp_path):
    labelled = {"start": 2, "end": 5, "label": 1}
    entries = [
        _entry(tmp_path / "bare.h5", {"start": 2, "end": 5}, ind1=1.0),
        _entry(tmp_path / "gone.h5", labelled),
        _entry(tmp_path / "rerun.h5", {**labelled, "individual": "ind2"}, ind1=1.0),
    ]

    plan = plan_training_files(entries)

    assert plan.animals == {}
    assert plan.left_out == [
        "bare: no bout is labelled",
        "gone: its pose file cannot be read",
        "rerun: its poses do not hold ind2",
    ]

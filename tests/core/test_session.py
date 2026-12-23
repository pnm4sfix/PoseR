"""Tests for poser.core.session."""

from __future__ import annotations

import json
import logging

import numpy as np

from poser.core.session import SessionManager


def _session(n: int) -> SessionManager:
    session = SessionManager()
    for i in range(n):
        session.add(f"recording_{i}.h5")
    return session


def test_removing_an_earlier_entry_keeps_the_last_entry_active():
    # The active index used to stay put while the queue shifted under it,
    # so it pointed one past the end and session.active raised IndexError.
    session = _session(3)
    active = session.activate(2)

    session.remove(0)

    assert session.active is active


def test_removing_an_earlier_entry_keeps_the_same_recording_active():
    # With entries left after the stale index, the next recording silently
    # became the active one.
    session = _session(4)
    active = session.activate(1)

    session.remove(0)

    assert session.active is active


def test_removing_a_later_entry_keeps_the_same_recording_active():
    session = _session(3)
    active = session.activate(0)

    session.remove(2)

    assert session.active is active


def test_removing_the_active_entry_leaves_none_active():
    session = _session(3)
    session.activate(1)

    session.remove(1)

    assert session.active is None


def test_next_pending_looks_after_the_active_entry_and_then_from_the_top():
    # It returned the first entry not done, which was the active one again.
    session = _session(4)
    assert session.next_pending() == 0

    session.activate(1)
    session.mark_done(2)
    assert session.next_pending() == 3

    session.mark_done(3)
    assert session.next_pending() == 0

    session.mark_done(0)
    assert session.next_pending() == 1  # only the active entry is left

    session.mark_done(1)
    assert session.next_pending() is None


def test_activating_an_entry_changes_no_status():
    # It set the status to active, which stayed on every entry opened before and
    # replaced done on a finished one.
    session = _session(3)
    session.mark_done(0)

    session.activate(1)
    session.activate(2)
    session.activate(0)

    assert [e.status for e in session.entries] == ["done", "pending", "pending"]


def test_entries_saved_as_active_or_loaded_load_as_pending(tmp_path):
    path = tmp_path / "day1.json"
    statuses = ["active", "done", "loaded", "pending"]
    entries = [{"pose_path": f"{s}.h5", "status": s} for s in statuses]
    entries.append({"pose_path": "no_status.h5"})
    path.write_text(json.dumps({"entries": entries, "active_idx": 1}))
    session = SessionManager()

    session.load(path)

    assert [e.status for e in session.entries] == [
        "pending",
        "done",
        "pending",
        "pending",
        "pending",
    ]
    assert session.active_idx == 1


def test_linking_a_pose_file_keeps_the_name_of_the_video_layer():
    # The name followed the pose file, so the video was loaded a second time and
    # covered the points.
    entry = SessionManager().add("", "videos/fish1.avi")
    assert entry.layer_name("video") == "fish1_video"

    entry.pose_path = "pose/fish1.avi_poser_coords.h5"

    assert entry.layer_name("video") == "fish1_video"
    assert entry.layer_name("points") == "fish1.avi_poser_coords_points"


def test_files_with_the_same_name_get_layers_with_different_names():
    # The second file was taken for loaded already, so its points were never drawn.
    session = SessionManager()
    files = ["day1/fish1.h5", "day2/fish1.h5", "day2/fish1.csv", "day2/fish1.csv"]
    entries = [session.add(file, "videos/rec.avi") for file in files]

    def names(kind: str) -> list[str]:
        return [session.claim_layer_name(entry, kind) for entry in entries]

    points = [
        "fish1_points",
        "day2_fish1_points",
        "day2_fish1_points_2",
        "day2_fish1_points_3",
    ]
    assert names("points") == points
    assert names("points") == points  # opening them again changes nothing
    assert names("video") == [
        "rec_video",
        "videos_rec_video",
        "videos_rec_video_2",
        "videos_rec_video_3",
    ]
    assert entries[1].layer_names == ["day2_fish1_points", "videos_rec_video"]


def test_a_layer_name_stays_with_its_file_after_the_entry_is_gone(tmp_path):
    # The layers of a removed entry stay in the viewer, and so do those of the
    # session before when another one is loaded.
    path = tmp_path / "day2.json"
    session = SessionManager()
    session.add("day1/fish1.h5")
    day2 = session.add("day2/fish1.h5")
    for entry in session.entries:
        session.claim_layer_name(entry, "points")

    session.remove(0)
    assert session.claim_layer_name(day2, "points") == "day2_fish1_points"

    session.save(path)
    session.load(path)
    [day2] = session.entries
    assert day2.layer_names == []
    assert session.claim_layer_name(day2, "points") == "day2_fish1_points"

    day1 = session.add("day1/fish1.h5")
    assert session.claim_layer_name(day1, "points") == "fish1_points"


def test_an_entry_keeps_its_layer_name_when_another_name_becomes_free():
    # The same video is in the list three times. Opening the last one again after the
    # first was removed loaded the video a second time, on top of the points.
    session = SessionManager()
    entries = [session.add(f"day1/pose{i}.h5", "day1/rec.avi") for i in range(3)]
    names = [session.claim_layer_name(entry, "video") for entry in entries]
    assert names == ["rec_video", "day1_rec_video", "day1_rec_video_2"]

    session.remove(0)

    for entry, name in zip(entries[1:], names[1:]):
        assert session.claim_layer_name(entry, "video") == name
        assert entry.layer_names == [name]


def test_each_session_starts_with_its_own_behaviour_label_map():
    # Label names lived in the Annotation panel and were lost when it was reopened.
    first, second = SessionManager(), SessionManager()

    first.behaviour_labels[3] = "swim"

    assert second.behaviour_labels == {0: "other", 1: "behaviour_1", 2: "behaviour_2"}


def test_activating_an_entry_logs_its_bouts_and_coords(caplog):
    # The Annotation panel takes its bouts from whichever entry is active.
    caplog.set_level(logging.DEBUG, logger="poser")
    session = _session(2)
    session.entries[1].bouts = [{"start": 0, "end": 5}, {"start": 9, "end": 14}]
    caplog.clear()

    session.activate(1)

    [record] = [
        record
        for record in caplog.records
        if record.name == "poser.core.session" and record.levelno == logging.INFO
    ]
    assert "Activated entry 1 (recording_1)" in record.getMessage()
    assert "2 bouts, coords for 0 individual(s)" in record.getMessage()


def test_loading_a_missing_session_file_logs_a_warning(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="poser")
    session = _session(1)
    missing = tmp_path / "day1.json"

    session.load(missing)

    assert len(session.entries) == 1
    [record] = [
        record
        for record in caplog.records
        if record.name == "poser.core.session" and record.levelno == logging.WARNING
    ]
    assert f"Session file {missing} does not exist" in record.getMessage()


def test_restoring_a_session_is_logged_not_printed(tmp_path, caplog, capsys):
    caplog.set_level(logging.DEBUG, logger="poser")
    path = tmp_path / "day1.json"
    saved = _session(2)
    saved.activate(1)
    saved.entries[1].bouts = [{"start": 0, "end": 5}]
    saved.save(path)
    labels = "{0: 'other', 1: 'behaviour_1', 2: 'behaviour_2'}"
    assert (
        "poser.core.session",
        logging.DEBUG,
        f"Saved 1 bouts (0 labelled) and behaviour labels {labels}; coords are not "
        "saved",
    ) in caplog.record_tuples
    caplog.clear()

    SessionManager().load(path)

    assert capsys.readouterr().out == ""
    [record] = [
        record
        for record in caplog.records
        if record.name == "poser.core.session" and record.levelno == logging.INFO
    ]
    assert f"Session restored from {path}: 2 entries, active=1" in record.getMessage()
    assert (
        "poser.core.session",
        logging.DEBUG,
        f"Restored 1 bouts (0 labelled) and behaviour labels {labels}; session files "
        "hold no coords",
    ) in caplog.record_tuples


def test_a_saved_session_keeps_its_bouts_labels_and_label_names(tmp_path):
    # Session files left them out, so Load Session lost every label.
    path = tmp_path / "day1.json"
    saved = _session(2)
    saved.behaviour_labels[3] = "swim"
    manual = {
        "start": np.int64(10),
        "end": np.int64(14),
        "coords": np.zeros((8, 3)),
        "ci": np.zeros(8),
        "classification": "",
        "bout_method": "manual",
        "individual": "ind2",
    }
    saved.entries[1].bouts = [
        {"start": 2, "end": 5, "label": 3, "label_source": "hand"},
        {"start": 6, "end": 9},
        manual,
    ]
    saved.save(path)
    session = SessionManager()

    session.load(path)

    assert session.entries[0].bouts == []
    assert session.entries[1].bouts == [
        {"start": 2, "end": 5, "label": 3, "label_source": "hand"},
        {"start": 6, "end": 9},
        {"start": 10, "end": 14, "individual": "ind2"},
    ]
    assert session.behaviour_labels == {
        0: "other",
        1: "behaviour_1",
        2: "behaviour_2",
        3: "swim",
    }


def test_loaded_label_names_always_name_label_0_other(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="poser")
    path = tmp_path / "day1.json"
    path.write_text(
        json.dumps({"entries": [], "behaviour_labels": {"0": "rest", "1": "swim"}})
    )
    session = SessionManager()

    session.load(path)

    assert session.behaviour_labels == {0: "other", 1: "swim"}
    [warning] = [
        record.getMessage()
        for record in caplog.records
        if record.name == "poser.core.session" and record.levelno == logging.WARNING
    ]
    assert f"Label 0 is always other; the name 'rest' in {path} is not used" in (
        warning
    )

    # A file saved before bouts and label names were kept leaves the names as they are.
    path.write_text(json.dumps({"entries": [{"pose_path": "fish1_DLC.h5"}]}))
    session.load(path)
    assert session.behaviour_labels == {0: "other", 1: "swim"}
    assert session.entries[0].bouts == []

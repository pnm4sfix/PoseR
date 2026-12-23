"""Tests for poser.core.batch.

These pin the behaviour that must survive the split of BatchJob into a config
dataclass and a runner. They deliberately do not assert the known Tier-1 bugs
(config is not a dataclass field, mode strings disagree with both callers,
progress_callback arity, missing BatchResult.success, ModelRegistry does not
exist) — those are fixed in later commits and get their own tests.
"""

from __future__ import annotations

import csv
import sys

import numpy as np
import pytest

from poser.core import batch
from poser.core.batch import BatchJob
from poser.core.settings import settings

MANIFEST_COLUMNS = ["pose_file", "video_file", "output", "status", "error"]


def _manifest_rows(output_dir) -> list[dict]:
    with open(output_dir / "batch_manifest.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_empty_job_returns_no_results(tmp_path):
    assert BatchJob(pose_files=[], output_dir=str(tmp_path)).run() == []


def test_empty_job_still_writes_a_manifest(tmp_path):
    BatchJob(pose_files=[], output_dir=str(tmp_path)).run()
    manifest = tmp_path / "batch_manifest.csv"
    assert manifest.exists()
    assert _manifest_rows(tmp_path) == []


def test_manifest_column_order(tmp_path):
    BatchJob(pose_files=[], output_dir=str(tmp_path)).run()
    with open(tmp_path / "batch_manifest.csv", newline="") as f:
        assert next(csv.reader(f)) == MANIFEST_COLUMNS


def test_unreadable_file_is_captured_not_raised(tmp_path):
    results = BatchJob(
        pose_files=[str(tmp_path / "missing.h5")], output_dir=str(tmp_path)
    ).run()
    assert len(results) == 1
    assert results[0].status == "error"
    assert results[0].error
    assert results[0].output_path == ""


def test_failure_is_about_the_file_not_a_programming_error(tmp_path):
    # The per-file except catches everything, so a NameError or TypeError in
    # the decode path would be recorded as an ordinary file failure. Assert on
    # the cause, not just that something failed.
    results = BatchJob(
        pose_files=[str(tmp_path / "missing.h5")], output_dir=str(tmp_path)
    ).run()
    error = results[0].error
    assert "not defined" not in error
    assert "positional argument" not in error
    assert "missing.h5" in error or "no such file" in error.lower()


def test_each_input_produces_one_manifest_row(tmp_path):
    names = ("missing.h5", "fehlt.h5", "żaba.h5")  # Windows' own encoding has no ż
    pose_files = [str(tmp_path / name) for name in names]
    results = BatchJob(pose_files=pose_files, output_dir=str(tmp_path)).run()
    rows = _manifest_rows(tmp_path)
    assert len(results) == 3
    assert len(rows) == 3
    assert [r["pose_file"] for r in rows] == pose_files


def test_one_failure_does_not_stop_the_rest(tmp_path):
    results = BatchJob(
        pose_files=[str(tmp_path / f"missing{i}.h5") for i in range(3)],
        output_dir=str(tmp_path),
    ).run()
    assert [r.status for r in results] == ["error", "error", "error"]


def test_decode_path_does_not_import_ultralytics(tmp_path):
    # The missing-file guard must stay ahead of the lazy ultralytics import,
    # otherwise this module cannot be tested without a GPU or model weights.
    sys.modules.pop("ultralytics", None)
    BatchJob(
        pose_files=[str(tmp_path / "missing.h5")], output_dir=str(tmp_path)
    ).run()
    assert "ultralytics" not in sys.modules


def test_pose_estimation_is_driven_by_the_video_list(tmp_path):
    # Before this was fixed, total came from pose_files, so a job with only
    # videos produced no results at all.
    videos = [str(tmp_path / f"v{i}.mp4") for i in range(2)]
    results = BatchJob(
        video_files=videos, mode="pose_estimation", output_dir=str(tmp_path)
    ).run()
    assert len(results) == 2
    assert [r.video_path for r in results] == videos


def test_pose_estimation_falls_back_to_pose_files(tmp_path):
    # The CLI's only positional argument is pose_files, so videos arrive there.
    videos = [str(tmp_path / f"v{i}.mp4") for i in range(2)]
    results = BatchJob(
        pose_files=videos, mode="pose_estimation", output_dir=str(tmp_path)
    ).run()
    assert len(results) == 2
    assert [r.video_path for r in results] == videos


def test_pose_estimation_reports_the_missing_video(tmp_path):
    results = BatchJob(
        video_files=[str(tmp_path / "gone.mp4")],
        mode="pose_estimation",
        output_dir=str(tmp_path),
    ).run()
    assert results[0].status == "error"
    assert "Video not found" in results[0].error


def test_behaviour_mode_still_pads_the_video_list(tmp_path):
    results = BatchJob(
        pose_files=[str(tmp_path / "a.h5"), str(tmp_path / "b.h5")],
        output_dir=str(tmp_path),
    ).run()
    assert len(results) == 2
    assert all(r.video_path == "" for r in results)


def test_results_carry_the_input_paths(tmp_path):
    pose = str(tmp_path / "missing.h5")
    results = BatchJob(pose_files=[pose], output_dir=str(tmp_path)).run()
    assert results[0].pose_path == pose
    assert results[0].video_path == ""


class _StubEstimator:
    """Stands in for PoseEstimator, so no video is decoded and no model loads."""

    def input_load(self, path):
        return 2

    def model_load(self, path, device):
        pass

    def iter_keypoints(self, mode, max_individuals=1):
        return iter(())

    def coords_from_keypoints(self, records):
        zeros = np.zeros((3, 2))
        return {"ind1": {"x": zeros, "y": zeros, "ci": zeros}}


def test_pose_estimation_writes_coords_under_output_dir(tmp_path, monkeypatch):
    # They used to land beside the video whatever output_dir said.
    monkeypatch.setattr(batch, "PoseEstimator", _StubEstimator)
    videos = tmp_path / "videos"
    videos.mkdir()
    output_dir = tmp_path / "out"
    results = BatchJob(
        video_files=[videos / "rec.avi"],
        mode="pose_estimation",
        output_dir=output_dir,
    ).run()
    assert results[0].status == "ok"
    assert results[0].output_path == str(output_dir / "rec.avi_poser_coords.h5")
    assert (output_dir / "rec.avi_poser_coords.h5").exists()
    assert list(videos.iterdir()) == []


def test_pose_estimation_runs_on_the_device_of_the_job(tmp_path, monkeypatch):
    devices = []

    class Estimator(_StubEstimator):
        def model_load(self, path, device):
            devices.append(device.type)

    monkeypatch.setattr(batch, "PoseEstimator", Estimator)
    monkeypatch.setattr(settings, "device", "cuda")

    BatchJob(
        video_files=["rec.avi"],
        mode="pose_estimation",
        output_dir=tmp_path,
        device="cpu",
    ).run()

    assert devices == ["cpu"]


def test_pose_estimation_writes_beside_the_video_without_output_dir(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(batch, "PoseEstimator", _StubEstimator)
    video = tmp_path / "videos" / "rec.avi"
    video.parent.mkdir()
    results = BatchJob(video_files=[video], mode="pose_estimation").run()
    assert results[0].output_path == str(video) + "_poser_coords.h5"
    assert (video.parent / "rec.avi_poser_coords.h5").exists()


def test_pose_estimation_does_not_overwrite_a_same_named_video(tmp_path, monkeypatch):
    # Two recordings called rec.avi in different folders map to one file under
    # output_dir, so the second would silently replace the first.
    monkeypatch.setattr(batch, "PoseEstimator", _StubEstimator)
    videos = [tmp_path / "a" / "rec.avi", tmp_path / "b" / "rec.avi"]
    for video in videos:
        video.parent.mkdir()
    results = BatchJob(
        video_files=videos, mode="pose_estimation", output_dir=tmp_path / "out"
    ).run()
    assert [r.status for r in results] == ["ok", "error"]
    assert "rec.avi" in results[1].error


@pytest.mark.parametrize(
    ("second", "output_dir"),
    [("b/rec.h5", "out"), ("b/Rec.h5", "out"), ("a/rec.csv", "out"), ("a/rec.csv", "")],
)
def test_behaviour_does_not_overwrite_a_same_named_recording(
    tmp_path, monkeypatch, second, output_dir
):
    # Both give rec_bouts.csv in one folder, and the first one's was lost.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "decode_behaviours", lambda pose_path, *args: pose_path)

    results = BatchJob(pose_files=["a/rec.h5", second], output_dir=output_dir).run()

    assert [r.status for r in results] == ["ok", "error"]
    assert f"The bouts of {second[2:]} would replace" in results[1].error


@pytest.mark.parametrize("status", ["error", "ok"])
def test_a_recording_without_a_result_does_not_block_a_same_named_one(
    tmp_path, monkeypatch, status
):
    def decode(pose_path, *args):
        if pose_path == "a/rec.h5" and status == "error":
            raise ValueError("a/rec.h5 is damaged")
        return "" if pose_path == "a/rec.h5" else "rec_bouts.csv"  # "": it has no bouts

    monkeypatch.setattr(batch, "decode_behaviours", decode)

    results = BatchJob(pose_files=["a/rec.h5", "b/rec.h5"], output_dir=tmp_path).run()

    assert [r.status for r in results] == [status, "ok"]


def test_same_named_recordings_can_be_decoded_beside_themselves(monkeypatch):
    monkeypatch.setattr(batch, "decode_behaviours", lambda pose_path, *args: pose_path)

    results = BatchJob(pose_files=["a/rec.h5", "b/rec.h5"]).run()

    assert [r.status for r in results] == ["ok", "ok"]

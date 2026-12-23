"""Tests for poser.training.finetune_yolo."""

from __future__ import annotations

import sys
import types

import yaml
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.utils.torch_utils import select_device

from poser.core.settings import settings
from poser.training.finetune_yolo import finetune_yolo


class _FakeYOLO:
    """Stands in for ultralytics.YOLO: checks what train() is given, trains nothing."""

    train_kwargs: dict = {}

    def __init__(self, weights):
        pass

    def train(self, **kwargs):
        _FakeYOLO.train_kwargs = kwargs
        args = get_cfg(overrides=kwargs)
        select_device(args.device)
        self.trainer = types.SimpleNamespace(save_dir=get_save_dir(args))


def test_ultralytics_accepts_the_arguments_and_the_automatic_device(
    tmp_path, monkeypatch
):
    # kpt_shape and device="auto" stopped every run before its first epoch.
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )

    finetune_yolo(tmp_path, project=tmp_path / "runs", num_keypoints=5)

    with open(_FakeYOLO.train_kwargs["data"]) as f:
        assert yaml.safe_load(f)["kpt_shape"] == [5, 3]


def test_a_named_device_reaches_ultralytics(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )

    finetune_yolo(tmp_path, project=tmp_path / "runs", device="cpu")

    assert _FakeYOLO.train_kwargs["device"] == "cpu"


def test_a_second_run_returns_its_own_folder(tmp_path, monkeypatch):
    # Ultralytics numbers the folder when the run name exists already.
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )
    first_run = tmp_path / "runs" / "run"
    first_run.mkdir(parents=True)

    run_dir = finetune_yolo(tmp_path, project=tmp_path / "runs")

    assert run_dir.parent == first_run.parent
    assert run_dir != first_run


def test_finetune_yolo_generates_data_yaml_with_val_dir(tmp_path, monkeypatch):
    # finetune_yolo passed val_dir to a builder that did not take it, so every
    # call without a ready-made data.yaml raised TypeError.
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )
    val_dir = tmp_path / "val" / "images"

    finetune_yolo(tmp_path, val_dir=val_dir, project=str(tmp_path / "runs"))

    with open(_FakeYOLO.train_kwargs["data"]) as f:
        data = yaml.safe_load(f)
    assert data["val"] == str(val_dir)


def test_extra_kwargs_override_named_defaults(tmp_path, monkeypatch):
    # A key such as batch reached dict() twice, once named and once through
    # **extra_kwargs, which raised TypeError.
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )

    finetune_yolo(
        tmp_path,
        data_yaml=tmp_path / "data.yaml",
        project=str(tmp_path / "project"),
        extra_kwargs={"batch": 8, "patience": 5},
    )

    assert _FakeYOLO.train_kwargs["batch"] == 8
    assert _FakeYOLO.train_kwargs["patience"] == 5
    assert _FakeYOLO.train_kwargs["epochs"] == 50


def test_runs_go_under_data_finetune_by_default(tmp_path, monkeypatch):
    # They used to go to poser_yolo_finetune/ in whatever folder Python started in.
    monkeypatch.setitem(
        sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO)
    )
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")

    run_dir = finetune_yolo(tmp_path, data_yaml=tmp_path / "data.yaml")

    assert _FakeYOLO.train_kwargs["project"] == str(tmp_path / "data" / "finetune")
    assert run_dir == tmp_path / "data" / "finetune" / "run"

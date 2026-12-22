"""A person sets PoseR up and uses the tools around it."""

from __future__ import annotations

import csv
import json
import os
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def test_install_torch_repairs_a_pytorch_that_does_not_start(
    run_poser, tmp_path, monkeypatch
):
    # Both packages are found before the real ones: a PyTorch that cannot be loaded, and
    # a pip that only writes down what it is asked for.
    packages = tmp_path / "packages"
    packages.mkdir()
    (packages / "torch.py").write_text("raise ImportError('PyTorch is broken')")
    (packages / "pip.py").write_text(
        "import json, sys\n"
        "with open('asked.jsonl', 'a') as file:\n"
        "    print(json.dumps(sys.argv[1:]), file=file)\n"
    )
    search_path = [str(packages), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, search_path)))

    done = run_poser("install-torch", "--cpu")

    assert done.returncode == 0, done.stdout + done.stderr
    lines = (tmp_path / "asked.jsonl").read_text().splitlines()
    replace, complete = (json.loads(line) for line in lines)
    assert "--force-reinstall" in replace
    for command in (replace, complete):
        index = command[command.index("--index-url") + 1]
        assert index == "https://download.pytorch.org/whl/cpu"


def test_batch_follows_animals_with_the_packages_that_poser_declares(
    run_poser, tmp_path, monkeypatch
):
    # This computer may have lap for another reason, so it is hidden unless PoseR asks
    # for it, and ultralytics may not download it in the middle of the work.
    setup = ConfigParser()
    setup.read(Path(__file__).parents[2] / "setup.cfg", encoding="utf-8")
    if "\nlap>=" not in setup["options"]["install_requires"]:
        (tmp_path / "lap.py").write_text("raise ImportError('lap is not installed')")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    yolo = YOLO("yolo11n-pose.yaml")
    yolo.model.kpt_shape = [17, 3]  # training would set it
    yolo.save(tmp_path / "untrained.pt")
    video = cv2.VideoWriter(
        str(tmp_path / "fish.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64)
    )
    for _ in range(3):
        video.write(np.full((64, 64, 3), 60, np.uint8))
    video.release()

    done = run_poser(
        "batch", "fish.avi", "--mode", "pose_estimation",
        "--checkpoint", "untrained.pt", "--output", "out",
    )  # fmt: skip

    assert done.returncode == 0, done.stdout + done.stderr
    with open(tmp_path / "out" / "batch_manifest.csv", newline="") as file:
        assert [(row["status"], row["error"]) for row in csv.DictReader(file)] == [("ok", "")]

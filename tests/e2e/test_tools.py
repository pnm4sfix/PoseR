"""A person sets PoseR up and uses the tools around it."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib import pyplot as plt
from ultralytics import YOLO

from poser import Animation, PoseDataset, animation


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


@pytest.mark.parametrize("behaviours", [1, 2])
def test_the_density_film_shows_every_behaviour(behaviours, monkeypatch):
    plt.switch_backend("Agg")  # a notebook opens no window either
    shown = []  # what a notebook displays under the cell
    monkeypatch.setattr(animation, "display", shown.append)
    poses = np.random.default_rng(0).normal(0, 25, (6 * behaviours, 3, 20, 9, 1))
    labels = np.repeat(np.arange(behaviours), 6)
    clips = PoseDataset(data=poses, labels=labels)

    Animation(clips, [(node, node + 1) for node in range(8)]).animate_kde()
    plt.close("all")

    frames = re.findall(r'data:image/png;base64,([^"]+)"', shown[0].data)
    assert len(frames) == 20
    picture = base64.b64decode(frames[-1].replace("\\\n", ""))
    pixels = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    # The axes are black on white, only a density is coloured.
    coloured = np.ptp(pixels.astype(int), axis=2) > 30
    assert all(half.any() for half in np.array_split(coloured, behaviours, axis=1))

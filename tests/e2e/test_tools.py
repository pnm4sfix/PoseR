"""A person sets PoseR up and uses the tools around it."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import shutil
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
import pytest
from matplotlib import get_data_path
from matplotlib import pyplot as plt
from ultralytics import YOLO

from poser import Animation, PoseDataset, animation
from poser._panels.helpers import PointsLayerManager
from poser.core.frame_export import save_frame_as_yolo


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


def test_finetune_trains_and_names_the_folder_of_the_run(
    run_poser, tmp_path, data_dir, monkeypatch
):
    # Ultralytics wants Arial for its charts and would search the whole computer and then
    # the internet, so it finds a font of matplotlib under that name in its own folder.
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    (tmp_path / "Ultralytics").mkdir()
    font = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    shutil.copy(font, tmp_path / "Ultralytics" / "Arial.ttf")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("COLUMNS", "300")  # keeps the printed folder on one line
    chance = np.random.default_rng(0)
    for frame in range(2):
        image = chance.integers(0, 255, (64, 64, 3), np.uint8)
        points = chance.uniform(10, 50, (9, 3))
        save_frame_as_yolo(image, points, frame, "fish", str(tmp_path / "frames"))
    YOLO("yolo11n-pose.yaml").save(tmp_path / "untrained.pt")
    earlier_run = data_dir / "finetune" / "run"
    earlier_run.mkdir(parents=True)

    done = run_poser(
        "finetune", "frames", "--weights", "untrained.pt", "--epochs", "1", "--batch", "2"
    )

    assert done.returncode == 0, done.stdout + done.stderr
    [weights] = data_dir.glob("finetune/*/weights/best.pt")
    assert weights.parents[1] != earlier_run
    assert f"Outputs: {weights.parents[1]}" in done.stdout
    assert YOLO(weights).model.kpt_shape == [9, 3]


def test_a_script_shows_tracked_points_over_the_frames(viewer):
    poses = np.random.default_rng(0).uniform(0, 200, (50, 9, 2))
    manager = PointsLayerManager(viewer)
    layer = manager.add_individual("fish", n_nodes=9)
    for frame, xy in enumerate(poses):
        manager.update_frame("fish", frame, xy)
    manager.flush()

    viewer.dims.set_current_step(0, 42)

    x, y = poses[42, 3]
    assert layer.get_value((42, y, x), world=True) == 42 * 9 + 3

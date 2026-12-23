"""A person copies the recipes of the docs and the README, one section at a time.

The recipes are read from the pages while the tests run, so a new recipe is tested
without a change here. Everything runs for real, except:

    poser install-torch  only prints what it would install (--dry-run)
    trainings            stop after one epoch and use clips of 10 frames and the processor,
                         which takes seconds instead of hours
    pose models          an untrained one stands in for the published ones, which are
                         downloaded; it finds an animal in every frame
    waiting              a script that sleeps goes on after a moment

Commands that are not PoseR's own (conda, pip, git, napari) are left out, and so is the
roadmap, which holds proposals.
"""

from __future__ import annotations

import csv
import glob
import json
import re
import shlex
import shutil
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import tables
import torch
import yaml
from matplotlib import get_data_path
from typer.testing import CliRunner
from ultralytics import YOLO
from ultralytics.nn.tasks import yaml_model_load
from ultralytics.utils import checks

from poser._panels import data_panel
from poser.cli.main import app
from poser.core.frame_export import save_frame_as_yolo
from poser.core.io import save_coords_as, save_to_h5
from poser.core.settings import settings
from poser.models.registry import _registry
from poser.skeletons.registry import get_skeleton
from poser.training.config import TrainingConfig

ROOT = Path(__file__).parents[2]
N_FRAMES = 1200  # W6 cuts bouts out of a recording up to frame 1180
_COMMAND = re.compile(r"^poser (?:.*[\\`]\n)*.*", re.MULTILINE)  # \ or ` ends a line
_INPUT_FILE = re.compile(r"[\w./*-]+\.(?:h5|npy|mp4|ckpt|pt)\b")


@dataclass
class Section:
    """The recipes below one heading, and the config files shown with them."""

    # The line in the document, the text, and whether it is Python.
    recipes: list[tuple[int, str, bool]] = field(default_factory=list)
    configs: list[dict] = field(default_factory=list)


def read_sections(document: Path) -> dict[str, Section]:
    """Return the sections of a page with code blocks, by their headings."""
    text = document.read_text(encoding="utf-8")
    sections: dict[str, Section] = {}
    heading = ""
    for part in re.finditer(r"^## ([^\n]+)|^```(\w*)\n(.*?)^```$", text, re.M | re.S):
        if part[1]:
            heading = part[1]
            continue
        language, block = part[2], part[3]
        section = sections.setdefault(heading, Section())
        line = text[: part.start(3)].count("\n") + 1
        if language == "yaml":
            section.configs.append(yaml.safe_load(block))
        elif language == "python":
            section.recipes.append((line, block, True))
        else:
            for command in _COMMAND.finditer(block):
                at = line + block[: command.start()].count("\n")
                # A PowerShell recipe takes the names of the files from a list.
                files = "listed1.h5 listed2.h5"
                typed = re.sub(r"\(Get-Content \S+\)", files, command[0])
                section.recipes.append((at, typed, False))
    return sections


def run_section(section: Section, config: dict, decoder: Path) -> dict[int, str]:
    """Follow the recipes of a section in the current folder, one after the other.

    Args:
        config: The decoder_config.yml of a section that shows none.

    Returns:
        By line of each recipe, what went wrong, or an empty string.
    """
    _write_input_files(section, config, decoder)
    outcome = {}
    names = {}  # the variables of Python, which the next recipe goes on with
    for line, text, is_python in section.recipes:
        try:
            if is_python:
                _run_python(line, text, names)
            else:
                _run_command(text)
            _check_batches()
        except (Exception, SystemExit) as exc:
            outcome[line] = traceback.format_exception_only(type(exc), exc)[-1].strip()
        else:
            outcome[line] = ""
    return outcome


def _run_python(line: int, code: str, names: dict) -> None:
    code = re.sub(r"epochs=\d+", "epochs=1", code)
    # The empty lines give errors the line numbers of the document.
    exec(compile("\n" * (line - 1) + code, "guide", "exec"), names)
    for value in names.values():
        if isinstance(value, subprocess.Popen) and value.wait() != 0:
            raise AssertionError(f"The process ended with exit code {value.returncode}")


def _run_command(command: str) -> None:
    command = re.sub(r"--epochs \d+", "--epochs 1", command)
    command = re.sub(r"[\\`]\n", " ", command)
    arguments = []
    for word in shlex.split(command, comments=True)[1:]:
        arguments += sorted(glob.glob(word)) or [word] if "*" in word else [word]
    if "install-torch" in arguments:
        arguments.append("--dry-run")
    for word in arguments:
        # A second training with the same name leaves the last.ckpt of the first one.
        if word.endswith("last.ckpt"):
            newer = list(Path(word).parent.glob("last-v*.ckpt"))
            assert not newer, f"{word} is not from the latest training"
    done = CliRunner().invoke(app, arguments)
    if done.exit_code != 0:
        raise AssertionError(f"{done.output}{done.exception!r}")


def _check_batches() -> None:
    """Fail for a batch in which a file failed, as poser batch itself does not."""
    for manifest in Path().rglob("batch_manifest.csv"):
        with open(manifest, newline="") as file:
            rows = list(csv.DictReader(file))
        assert rows, f"{manifest} lists no files"
        for row in rows:
            assert row["status"] == "ok", row["error"]
            # The poses that the untrained model finds hardly move.
            still = "poser_coords" in row["pose_file"]
            assert row["output"] or still, f"no bouts found in {row['pose_file']}"


def _write_input_files(section: Section, config: dict, decoder: Path) -> None:
    """Write small files with the names that the recipes of a section use."""
    recipes = "\n".join(text for _, text, _ in section.recipes)
    # Path("data/").glob("*.h5") finds the files data/*.h5.
    recipes = re.sub(r'Path\("([^"]+)/"\)\.glob\("', r'"\1/', recipes)
    for shown in section.configs:
        if "model" in shown:
            config = shown
        else:
            Path(f"{shown['name']}.yaml").write_text(yaml.safe_dump(shown))
    config = {
        **config,
        "data": {**config.get("data", {}), "T": 10, "T2": 10},
        "trainer": {**config.get("trainer", {}), "max_epochs": 1, "accelerator": "cpu"},
    }
    for name in {"decoder_config.yml", *re.findall(r"[\w./]+\.yml", recipes)}:
        Path(name).write_text(yaml.safe_dump(config))
        TrainingConfig.from_yaml(name)  # a value that PoseR refuses stops here
    nodes = config["model"].get("num_nodes", 9)
    if species := re.search(r"--species (\w+)", recipes):
        nodes = get_skeleton(species[1]).num_nodes
    if keypoints := re.search(r"--keypoints (\d+)", recipes):
        nodes = int(keypoints[1])
    behaviours = {0: "other", 1: "swim"}
    if "behaviour_schema" in config:
        behaviours = config["behaviour_schema"]["labels"]

    trainings = r"^poser train (?:.*\\\n)*.*|\.train\([^)]*"
    trained_on = " ".join(re.findall(trainings, recipes, re.MULTILINE))
    # What PoseR saves in a recipe has to be there for the next one without help.
    made = {"runs", *re.findall(r"--output (\w+)", recipes)}
    for name in _INPUT_FILE.findall(recipes):
        if name.split("/")[0] in made:
            continue
        for replacement in ("fish1", "fish2") if "*" in name else ("",):
            path = Path(name.replace("*", replacement))
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".mp4":
                _write_video(path)
            elif path.suffix == ".pt":
                _write_pose_model(path, nodes)
            elif path.suffix == ".ckpt":
                shutil.copy(decoder, path)
            elif path.name.startswith("Zebtest"):
                _write_published_clips(path.parent, nodes)
            elif path.suffix == ".npy":
                _write_training_files(path, nodes, behaviours)
            elif path.name.endswith("poser_coords.h5"):
                x, y, ci = _swim(N_FRAMES, 3)  # head, centre and tail
                save_coords_as({"animal1": {"x": x, "y": y, "ci": ci}}, path)
            elif name in trained_on:
                _write_labelled_bouts(path, nodes, behaviours)
            else:
                _write_deeplabcut_file(path, nodes)
    for folder in re.findall(r"\w+_frames/", recipes):
        rng = np.random.default_rng(0)
        for frame in range(2):
            image = rng.integers(0, 255, (64, 64, 3), np.uint8)
            points = rng.uniform(10, 50, (nodes, 3))
            save_frame_as_yolo(image, points, frame, "fish", folder)


def _swim(n_frames: int, nodes: int) -> np.ndarray:
    """x, y and confidence, (3, V, T), of a fish that turns every 15 frames."""
    rng = np.random.default_rng(0)
    heading = np.repeat(rng.uniform(-np.pi, np.pi, n_frames // 15), 15)
    angles = heading + 0.2 * np.arange(nodes)[:, None]
    x = 300 + np.cumsum(10 * np.cos(angles), axis=0)
    y = 300 + np.cumsum(10 * np.sin(angles), axis=0)
    xy = np.stack([x, y]) + rng.normal(0, 0.3, (2, *x.shape))
    return np.concatenate([xy, np.full((1, *x.shape), 0.9)])


def _write_deeplabcut_file(path: Path, nodes: int) -> None:
    values = _swim(N_FRAMES, nodes).swapaxes(0, 1).reshape(-1, N_FRAMES).T
    columns = pd.MultiIndex.from_product(
        [["model"], [f"point{v}" for v in range(nodes)], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    pd.DataFrame(values, columns=columns).to_hdf(path, key="df_with_missing")


def _write_training_files(path: Path, nodes: int, behaviours: dict) -> None:
    """Write what Save Training Data in the Annotation panel does."""
    pose = _swim(120, nodes).swapaxes(1, 2)[..., np.newaxis]  # (C, T, V, M)
    stem = path.name.removesuffix("_pose.npy")
    np.save(path, pose)
    labels = np.arange(120) // 10 % len(behaviours)
    np.save(path.with_name(f"{stem}_labels.npy"), labels)
    schema = {str(number): name for number, name in behaviours.items()}
    path.with_name(f"{stem}_schema.json").write_text(json.dumps(schema))


def _write_published_clips(folder: Path, nodes: int) -> None:
    """Write a test set as the paper published it, (N, C, T, V, M), with its labels."""
    clip = _swim(30, nodes).swapaxes(1, 2)[..., np.newaxis]
    np.save(folder / "Zebtest.npy", np.stack([clip] * 4))
    np.save(folder / "Zebtest_labels.npy", [0, 1, 2, 0])


class _LabelTable(tables.IsDescription):
    number = tables.Int32Col()
    classification = tables.StringCol(16)
    n_nodes = tables.Int32Col()
    start = tables.Int32Col()
    stop = tables.Int32Col()


def _write_labelled_bouts(path: Path, nodes: int, behaviours: dict) -> None:
    x, y, ci = _swim(30, nodes)
    coords = np.stack([np.tile(np.arange(30), nodes), y.ravel(), x.ravel()], axis=1)
    bout = {"coords": coords, "ci": ci.ravel(), "start": 0, "stop": 30}
    bouts = {
        number: {**bout, "classification": behaviours[number % len(behaviours)]}
        for number in range(8)
    }
    Path(save_to_h5({1: bouts}, path.with_suffix(""), nodes, _LabelTable)).replace(path)


def _write_video(path: Path) -> None:
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 64))
    for _ in range(3):
        video.write(np.full((64, 64, 3), 90, np.uint8))
    video.release()


def _write_pose_model(path: Path, nodes: int) -> None:
    layout = path.with_name("yolo11n-animal.yaml")
    layout.write_text(
        yaml.safe_dump(
            {**yaml_model_load("yolo11n-pose.yaml"), "kpt_shape": [nodes, 3]}
        )
    )
    yolo = YOLO(layout)
    yolo.model.kpt_shape = [nodes, 3]  # training would set it
    with torch.no_grad():
        for branch in yolo.model.model[-1].cv3:
            branch[-1].bias.fill_(5)  # sees an animal everywhere
    yolo.save(path)


@pytest.fixture(scope="module")
def decoder(tmp_path_factory) -> Path:
    """A decoder for 9 body points that poser train made in one epoch."""
    folder = tmp_path_factory.mktemp("decoder")
    pose_file, config_file = folder / "fish_pose.npy", folder / "config.yml"
    behaviours = {0: "other", 1: "swim", 2: "freeze", 3: "turn"}
    _write_training_files(pose_file, 9, behaviours)
    config = {
        "data": {"T": 10, "T2": 10},
        "model": {"layout": "zebrafish", "num_class": 4},
        "trainer": {"max_epochs": 1, "accelerator": "cpu"},
    }
    config_file.write_text(yaml.safe_dump(config))
    command = ["train", pose_file, "-c", config_file, "-o", folder, "-n", "v1"]
    done = CliRunner().invoke(app, list(map(str, command)))
    assert done.exit_code == 0, done.output
    return folder / "v1" / "checkpoints" / "last.ckpt"


@pytest.fixture
def project(tmp_path, data_dir, monkeypatch) -> Path:
    """An empty folder in which the recipes run."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POSER_DATA_DIR", str(data_dir))  # for trainings from Python
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(_registry, "_archs", dict(_registry._archs))
    pause = time.sleep
    monkeypatch.setattr(time, "sleep", lambda seconds: pause(min(seconds, 0.2)))
    # Ultralytics wants Arial for its charts and would look for it on the internet.
    font = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    shutil.copy(font, tmp_path / "Arial.ttf")
    monkeypatch.setattr(checks, "USER_CONFIG_DIR", tmp_path)
    return tmp_path


DOCS = ROOT / "docs"
PAGES = {
    page.relative_to(ROOT).as_posix(): read_sections(page)
    for page in [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]
    if page.name != "roadmap.md"
}
# This page shows every line that a decoder_config.yml can have.
[CONFIG] = [
    config
    for section in PAGES["docs/reference/configuration.md"].values()
    for config in section.configs
]


@pytest.mark.parametrize(
    ("page", "heading"),
    [
        (page, heading)
        for page, sections in PAGES.items()
        for heading, section in sections.items()
        if section.recipes
    ],
)
def test_the_recipes_run_as_they_are_written(page, heading, project, decoder):
    outcome = run_section(PAGES[page][heading], CONFIG, decoder)

    failed = {f"line {line}": error for line, error in outcome.items() if error}
    assert not failed, "\n\n".join(f"{at}: {error}" for at, error in failed.items())


def test_labels_given_in_python_are_shown_in_napari(
    project, decoder, open_panel, monkeypatch
):
    page = PAGES["docs/guides/annotate-behaviours.md"]
    outcome = run_section(page["Let a decoder label first"], CONFIG, decoder)
    assert not any(outcome.values()), outcome
    [saved] = project.glob("*_session.json")
    monkeypatch.setattr(
        data_panel.QFileDialog, "getOpenFileName", lambda *args: (str(saved), "")
    )
    data, annotation = open_panel("data"), open_panel("annotation")

    data._on_load_session()
    data._session_list.setCurrentRow(0)
    data._on_activate()

    bouts = annotation._bout_list
    assert bouts.count()
    assert all("decoder]" in bouts.item(i).text() for i in range(bouts.count()))

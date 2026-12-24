"""Write the data of the recording that readers can explore on the pages.

It takes the published test recording and the published decoder for zebrafish larvae.
Run it again after a change to the search for bouts or to the decoding:

    python docs/make_recording.py \\
        data/PoseRTestData/test_DLC_file.h5 \\
        data/PoseRTestData/test_classification_file.h5 \\
        data/PoseRTestData/decoder_config.yml \\
        BehaviourModels/preprint/zeblr.ckpt

It writes recording.json, recording-curve.bin and recording-points-*.bin into
docs/site/data. The decoder needs some minutes for its labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from poser import PoseR, get_skeleton, read_dlc
from poser.core.bout_detection import orthogonal_variance
from poser.core.inference import Inference
from poser.core.io import read_classification_h5
from poser.core.scoring import class_names_from_config, labelled_bouts
from poser.core.settings import resolve_device

DATA = Path(__file__).parent / "site" / "data"
SKELETON = "zebrafishlarvae"
EVERY = 4  # of so many frames, one is kept
STEPS_PER_PIXEL = 100  # the points are whole numbers of these steps
STEPS_OF_CURVE = 30_000  # the same for a movement of 1 on the curve
POSES_PER_FILE = 3200
# The page starts at the threshold with which the panel starts, and goes on in the
# steps of the panel until no bout is left.
FIRST_THRESHOLD, THRESHOLD_STEP = 2.0, 0.5


def read_points(pose_file: Path) -> np.ndarray:
    """Return x and y of the only animal, as (body point, frame, 2)."""
    [pose] = read_dlc(pose_file).values()
    return np.stack([np.array(pose["x"]), np.array(pose["y"])], axis=-1)


def find_hills(points: np.ndarray, fps: float, center: int) -> tuple[np.ndarray, dict]:
    """Find the bouts of all thresholds.

    Returns:
        The smoothed curve, and what belongs to it: the height that a threshold of 1
        stands for, and one record per bout with the highest threshold that finds it.
    """
    n_points, n_frames, _ = points.shape
    frames = np.tile(np.arange(n_frames), n_points)
    rows = np.column_stack([frames, points[..., 1].ravel(), points[..., 0].ravel()])

    highest = {}
    threshold = FIRST_THRESHOLD
    while True:
        bouts, curve, height, _ = orthogonal_variance(
            rows, center, fps, n_points, amd_threshold=threshold
        )
        if not bouts:
            break
        highest.update(dict.fromkeys(bouts, threshold))
        threshold += THRESHOLD_STEP

    hills = [
        {
            "start": start,
            "stop": stop,
            "top": start + int(curve[start:stop].argmax()),
            "highest": threshold,
        }
        for (start, stop), threshold in sorted(highest.items())
    ]
    return curve, {"heightOfOne": round(height / threshold, 6), "hills": hills}


def decode(pose_file: Path, decoder: Path, names: dict[int, str]) -> dict:
    """Return what the decoder says in every frame, and how it is given the poses."""
    inference = Inference()
    settings = inference.model_load(decoder, resolve_device("auto"))
    inference.input_load(pose_file)
    inference.input_adapt()
    labels = np.concatenate(list(inference.iter_predictions()))
    changes = (np.flatnonzero(np.diff(labels)) + 1).tolist()
    return {
        "clip": settings["T"],
        "center": settings["center_node"],
        "head": settings["head_node"],
        "decoder": [
            {"start": start, "stop": stop, "label": names[int(labels[start])]}
            for start, stop in zip([0, *changes], [*changes, len(labels)])
        ],
    }


def read_person(file: Path) -> list[dict]:
    """Return the bouts that a person marked, with their labels."""
    bouts = labelled_bouts(read_classification_h5(file))
    return [
        {"start": bout.start, "stop": bout.stop, "label": bout.name} for bout in bouts
    ]


def write_json(facts: dict, path: Path) -> None:
    """Write facts with every record of a list on a line of its own."""
    parts = []
    for name, value in facts.items():
        text = json.dumps(value)
        if isinstance(value, list) and isinstance(value[0], dict):
            records = ",\n    ".join(map(json.dumps, value))
            text = f"[\n    {records}\n  ]"
        parts.append(f"  {json.dumps(name)}: {text}")
    path.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")


def write_numbers(numbers: np.ndarray, steps: int, path: Path) -> None:
    """Write numbers as whole steps with 16 bits each, the lower byte first."""
    np.round(numbers * steps).astype("<i2").tofile(path)


def main() -> None:
    """Read the paths from the command line and write all files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("poses", type=Path, help="the pose file of the recording")
    parser.add_argument("labels", type=Path, help="the bouts that a person labelled")
    parser.add_argument("config", type=Path, help="the names of the behaviours")
    parser.add_argument("decoder", type=Path, help="the trained decoder")
    paths = parser.parse_args()

    fps = PoseR(config=paths.config).config.data.fps
    classes = class_names_from_config(paths.config)
    points = read_points(paths.poses)
    decoded = decode(paths.poses, paths.decoder, classes.names)
    curve, found = find_hills(points, fps, decoded["center"])
    facts = {
        "frames": points.shape[1],
        "framesPerSecond": fps,
        "every": EVERY,
        "bodyPoints": len(points),
        "connections": get_skeleton(SKELETON).edges,
        "stepsPerPixel": STEPS_PER_PIXEL,
        "stepsOfCurve": STEPS_OF_CURVE,
        "posesPerFile": POSES_PER_FILE,
        "ignored": sorted(classes.ignored),
        "person": read_person(paths.labels),
        **decoded,
        **found,
    }

    DATA.mkdir(exist_ok=True)
    write_json(facts, DATA / "recording.json")
    write_numbers(curve[::EVERY], STEPS_OF_CURVE, DATA / "recording-curve.bin")
    poses = points[:, ::EVERY].swapaxes(0, 1)  # one pose after the other
    for number, first in enumerate(range(0, len(poses), POSES_PER_FILE)):
        part = poses[first : first + POSES_PER_FILE]
        write_numbers(part, STEPS_PER_PIXEL, DATA / f"recording-points-{number}.bin")


if __name__ == "__main__":
    main()

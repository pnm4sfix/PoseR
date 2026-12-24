# PoseR in Python

This page is for people who write Python scripts or notebooks. For each task it has a short example that you can copy.
Put the names of your own files in place of those in the examples.

You do not need napari for any of them. The class `PoseR` does most of the work. It takes a `decoder_config.yml` with
your settings (see [Configuration](configuration.md)), or uses the default settings if you give none.

| Method of `PoseR` | What it gives you |
|-|-|
| `PoseR(config=None, device="auto")` | The object with all methods below. `device` is where decoding runs: `"cpu"`, `"cuda"`, `"mps"` or `"auto"` |
| `load(pose_file, *, confidence_threshold=None, bodypoints=None)` | The poses of every animal |
| `detect_bouts(coords_data, *, individual=None, method="orthogonal", fps=None, center_node=None)` | The bouts of one animal |
| `preprocess(coords_data, bouts, *, individual=None)` | The bouts as one array of clips |
| `predict(pose_file=None, *, coords_data=None, checkpoint, individual=None)` | A label for every frame |
| `batch(pose_files, *, checkpoint=None, mode="behaviour", output_dir=None, n_individuals=1)` | A table of labelled bouts for every file |
| `train(files, *, config_path=None, epochs=None, run_name=None, blocking=True)` | A new decoder |
| `list_skeletons()`, `get_skeleton(name)` | The skeletons, see [Skeletons](skeletons.md) |

`individual` is the name of an animal in the file. Without it, PoseR takes the first one.

## Open a pose file

```python
from poser import read_coords

coords = read_coords("fish01_DLC.h5")

for animal, pose in coords.items():
    n_points, n_frames = pose["x"].shape
    print(animal, n_points, "body points,", n_frames, "frames")
```

`pose` has the keys `x`, `y` and `ci`, the confidence. Each holds a table with one row per body point and one column per
frame: a pandas DataFrame for DeepLabCut files, a NumPy array for the others.

With `confidence_threshold=0.6`, points with a lower confidence become NaN. In DeepLabCut files, `clean=True` fills them
with a line between the good points before and after them. `bodypoints=["head", "tail"]` keeps only these points, also
in DeepLabCut files only.

## Find bouts

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")
coords = p.load("fish01_DLC.h5")
bouts = p.detect_bouts(coords, method="orthogonal")

print(len(bouts), "bouts")
print(bouts[0])  # for example {'start': 10, 'end': 15}
```

`end` is the first frame after the bout. The other method is `"egocentric"`. [How PoseR finds
bouts](../explanation/bout-detection.md) explains both.

To work with the clips yourself, for example with another program for machine learning, turn the bouts into one array:

```python
clips = p.preprocess(coords, bouts)
print(clips.shape)  # (bouts, channels, frames, body points, animals)
```

## Label every frame

You need a trained decoder, a `.ckpt` file.

```python
from poser import PoseR

p = PoseR()
labels = p.predict("fish01_DLC.h5", checkpoint="v3.ckpt")

print(labels[0])  # the number of the behaviour in frame 0
```

`labels` is a dictionary with one entry per frame. The decoder brings its own settings, so a config is not needed here.

## Label the bouts of many files

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")
results = p.batch(
    pose_files=["fish01.h5", "fish02.h5"],
    checkpoint="v3.ckpt",
    output_dir="results/",
)

for result in results:
    if result.success:
        print(result.pose_path, "->", result.output_path)
    else:
        print(result.pose_path, "failed:", result.error)
```

A file that fails does not stop the others. `result.output_path` is empty if no bout was found. The
[tables](file-formats.md#bouts-of-a-batch) are in `results/`.

## Find the poses in videos

```python
from poser import BatchJob

job = BatchJob(
    video_files=["fish01.mp4", "fish02.mp4"],
    mode="pose_estimation",
    checkpoint="my_pose.pt",
    output_dir="poses/",
    n_individuals=1,
)
for result in job.run():
    print(result.output_path or result.error)
```

`n_individuals` is the largest number of animals to find in a frame.

## Train a decoder

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")
p.train(files=["labelled_pose.npy"], epochs=200, run_name="v1")
```

`labelled_labels.npy` has to be in the same folder. Keep `labelled_schema.json` there too: it holds the names of the
behaviours. The **Annotation** panel [saves all three](file-formats.md#training-data). The decoder is saved in the [data
folder](file-formats.md#where-generated-files-are-saved), under `runs/v1/checkpoints`.

In a notebook, `blocking=False` lets you go on while the training runs in the background:

```python
import time

training = p.train(
    files=["labelled_pose.npy"],
    epochs=200,
    run_name="v2",
    blocking=False,  # do not wait for the end
)

while training.poll() is None:
    print("still training")
    time.sleep(30)
print("Done, exit code:", training.returncode)
```

The exit code 0 means that the training succeeded. `training.terminate()` stops it early.

## Change the settings

```python
from poser import PoseR, TrainingConfig

config = TrainingConfig.from_yaml("decoder_config.yml")
config.data.fps = 50
config.trainer.max_epochs = 100
config.to_yaml("faster_camera.yml")

p = PoseR(config=config)
```

## Prepare a session for napari

Run this in the folder of your files. The session holds only where they are, and there is no message if one of them is missing.

```python
from pathlib import Path

from poser import SessionManager

session = SessionManager()
session.behaviour_labels = {0: "other", 1: "swim", 2: "freeze"}
for name in ["fish01", "fish02"]:
    session.add(Path(f"{name}.h5").resolve(), Path(f"{name}.mp4").resolve())
session.save("my_session.json")
```

Open the file with **Data → Load Session**. To add bouts and labels as well, see
[Let a decoder label first](../guides/annotate-behaviours.md#let-a-decoder-label-first).

## Look up a skeleton

```python
from poser import get_skeleton, list_skeletons

print(list_skeletons())

skeleton = get_skeleton("zebrafish")
print(skeleton.num_nodes, skeleton.node_names)
```

## All names

These names can be imported with `from poser import …`:

| Name | What it is |
|-|-|
| `PoseR` | The class at the top of this page |
| `read_coords` | Opens any pose file |
| `read_dlc`, `read_sleap` | Open a file from DeepLabCut or SLEAP |
| `save_to_h5` | Saves labelled bouts as `<name>_classification.h5` |
| `orthogonal_variance`, `egocentric_variance` | The two methods that find bouts |
| `manual_bout` | Makes a bout from a start and an end that you choose, see [Find bouts](../guides/extract-bouts.md) |
| `preprocess_bouts` | Turns bouts into clips |
| `PoseDataset` | Gives poses and labels to PyTorch |
| `SessionManager` | The list of recordings in the **Data** panel |
| `BatchJob` | A run over many files, see [Process many recordings](../guides/batch-processing.md) |
| `get_skeleton`, `list_skeletons` | The skeletons |
| `register_model`, `list_models`, `load_model` | The kinds of networks, see [Add a model](../guides/add-a-model.md) |
| `TrainingConfig` | The settings in `decoder_config.yml` |
| `PoseRTrainer` | Trains a network that you built yourself |
| `PoserWidget`, `HyperParams`, `ZebData`, `Animation` | From the first version of PoseR, kept for older scripts |

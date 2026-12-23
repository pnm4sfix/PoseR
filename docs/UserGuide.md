# PoseR User Guide

**Version:** 2.0 · **Last updated:** December 2026

PoseR is a multi-species behaviour decoding toolkit built on top of napari.  
It ingests pose estimation keypoints (DeepLabCut, SLEAP, or PoseR-native), detects
locomotion bouts, lets you label them, trains a graph-neural-network classifier
(ST-GCN), and runs inference — all without leaving napari or, if you prefer,
entirely from the command line or a Python script.

---

## Contents

1. [Installation & Setup](#1-installation--setup)
2. [Concepts & Data Flow](#2-concepts--data-flow)
3. **Workflows**
   - [W1 — I already have pose estimation; I want to annotate behaviours](#w1--i-already-have-pose-estimation-i-want-to-annotate-behaviours)
   - [W2 — I need to run pose estimation first, then annotate](#w2--i-need-to-run-pose-estimation-first-then-annotate)
   - [W3 — I want to train a behaviour decoder from my annotations](#w3--i-want-to-train-a-behaviour-decoder-from-my-annotations)
   - [W4 — I want to fine-tune a pose estimation model for my species](#w4--i-want-to-fine-tune-a-pose-estimation-model-for-my-species)
   - [W5 — I want to extract swim bouts and save the raw trajectories](#w5--i-want-to-extract-swim-bouts-and-save-raw-trajectories)
   - [W6 — I want to define behaviours manually (no automatic detection)](#w6--i-want-to-define-behaviours-manually-no-automatic-detection)
   - [W7 — I have pre-trained pose + behaviour models; I want to analyse a dataset](#w7--i-have-pre-trained-pose--behaviour-models-i-want-to-analyse-a-dataset)
   - [W8 — Full pipeline: pose → annotate → train → deploy](#w8--full-pipeline-pose--annotate--train--deploy)
   - [W9 — Active learning: use a weak model to pre-label, then correct](#w9--active-learning-use-a-weak-model-to-pre-label-then-correct)
   - [W10 — Cross-species transfer: adapt a zebrafish model to mouse](#w10--cross-species-transfer-adapt-a-zebrafish-model-to-mouse)
   - [W11 — Batch analysis: process a whole experimental cohort overnight](#w11--batch-analysis-process-a-whole-experimental-cohort-overnight)
   - [W12 — Python / notebook API (no GUI required)](#w12--python--notebook-api-no-gui-required)
   - [Identity — I filmed several animals together and want to know who is who](guides/identity.md)
4. [CLI Reference](#4-cli-reference)
5. [Configuration Reference](#5-configuration-reference)
6. [Defining Custom Skeletons](#6-defining-custom-skeletons)
7. [Registering Custom Model Architectures](#7-registering-custom-model-architectures)
8. [Suggested Additional Features & Roadmap](#8-suggested-additional-features--roadmap)

---

## 1. Installation & Setup

```bash
# 1. Create a dedicated environment (Python 3.10+)
conda create -n poser python=3.10
conda activate poser

# 2. Install PoseR
pip install poser-napari

# GPU support (optional but recommended for training)
poser install-torch   # finds your graphics card and installs the PyTorch that fits it

# 3. Scaffold a new project folder
mkdir my_project && cd my_project
poser init --species zebrafish --classes 4
# Creates decoder_config.yml pre-filled for zebrafish with 4 behaviour classes:
# "other" and 3 behaviours. --species takes a name from: poser skeleton list

# 4. Launch napari
napari
# → Plugins → PoseR
```

**Supported input formats**

| Source | File extension | Notes |
|--------|---------------|-------|
| DeepLabCut | `.h5`, `.csv` | Multi-animal supported |
| SLEAP | `.h5` (Analysis export) | |
| PoseR native | `.h5` | Written by PoseR itself |

---

## 2. Concepts & Data Flow

```
Video file                  Pose file (.h5 / .csv)
     │                             │
     └──────────────┬──────────────┘
                    ▼
            [Data Panel]
        Load into Session table
                    │
                    ▼
          [Analysis Panel]
      Detect bouts  OR  draw manually
                    │
                    ▼
        [Annotation Panel]
         Assign behaviour labels
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
   Save  .npy          [Inference Panel]
  (training data)    Predict with checkpoint
                              │
                              ▼
                    predictions.json / .npy
```

**Key terms**

| Term | Meaning |
|------|---------|
| **Session** | A collection of (pose file, video) pairs loaded together. Survives as `session.json`. |
| **Bout** | A time window (start frame → end frame) of candidate behaviour. |
| **Classification file** | An HDF5 file storing pose clips + their behaviour labels, used as training data. Saved from Python (W6); the Annotation Panel saves `.npy` files instead (W1). |
| **Skeleton** | A species-specific adjacency graph (edges between keypoints). Built-in or custom YAML. |
| **Checkpoint** | A file holding trained model weights: `.ckpt` for a behaviour decoder, `.pt` for a YOLO pose model. |

### Where generated files are saved

Every file PoseR generates goes into a subfolder of one data folder unless you
choose otherwise. In a source checkout that folder is `data/` in the
repository. An installed package has no repository, so it uses
`~/.poser/data/`. Set the `POSER_DATA_DIR` environment variable to use another
folder.

In napari, each save opens a dialog already pointing at the default, so
pressing **Save** accepts it and typing a name changes it. Runs over several
files ask for a folder once and name each file after its input. On the command
line, `--output` overrides the default.

| Output | Saved by | Default folder |
|--------|----------|----------------|
| `<video>_poser_coords.h5` | Inference Panel, Pose Estimation | `data/pose/` |
| `<stem>_predictions.npy` and `.csv`; with several animals one pair per animal, `<stem>_<animal>_predictions.npy` and `.csv` | Inference Panel, Behaviour Decoding; `poser predict-npy` | `data/predictions/` |
| `<stem>.predictions.json` | `poser predict` | `data/predictions/` |
| `<stem>_pose.npy`, `_labels.npy`, `_schema.json`; with labelled bouts of several animals one set per animal, `<stem>_<animal>_pose.npy` and so on | Annotation Panel, Save Training Data; Train Panel, Use session files | `data/training/` |
| YOLO `images/` and `labels/`, `classification_frames.h5` | Analysis Panel, Save Current Frame | `data/frames/` |
| Confusion matrix `.png`, `_metrics.csv`, `_matrix.csv` | Metrics Panel, Export | `data/metrics/` |
| `session.json` | Data Panel, Save Session | `data/sessions/` |
| `<run name>/` with checkpoints and logs | Train Panel; `poser train` | `data/runs/` |
| Batch outputs and `batch_manifest.csv` | `poser batch`; `PoseR.batch()` | `data/batch/` |
| YOLO fine-tuning runs | `poser finetune` | `data/finetune/` |
| `<checkpoint>.repaired.ckpt` | `poser model repair` | `data/models/` |
| `poser.log`, the panels' log | every panel | `data/logs/` |

### Logs

The panels log what each button received, decided and produced. Messages from
INFO up appear in the terminal napari was started from; start napari with
`POSER_LOG_LEVEL=DEBUG` to see everything there. The log file
`data/logs/poser.log` always keeps everything from DEBUG up, in at most four
files of 5 MB (`poser.log`, then `poser.log.1` to `poser.log.3`), so it can be
attached to a bug report.

---

## W1 — I already have pose estimation; I want to annotate behaviours

**You have:** DLC / SLEAP `.h5` files and a matching video.  
**You want:** Labelled behaviour clips ready for training.

### napari GUI

1. `Plugins → PoseR` — open the **Data**, **Analysis**, **Annotation**, **Inference** and **Train** panels one after the other; each is docked on the right.

2. **Data Panel → Add Pose File(s)…** — select your `.h5` output file(s).  
   To see the video too, add it with **Add Video(s)…**. It is an entry of its own: activate it first, then the pose file,
   and click the eye of the video in napari's layer list to show it again.

3. The file(s) appear in the **Session Table** as ⚪ pending. Double-click (or **Activate**) to load the first one.

4. **Analysis Panel**
   - Set *FPS* to match your recording, and *Center node index* to a body point in the middle of the animal (counted from 0).
   - Choose method: `orthogonal` (default, works for any locomoting animal) or `egocentric`.
   - Adjust the *Threshold* until the detected bouts align with visible movement. A higher value finds fewer, stronger bouts;
     it starts at 2 for `orthogonal` and at 7 for `egocentric`.
   - Click **▶ Detect Bouts Automatically**.

5. **Annotation Panel** — the bouts are listed as soon as Detect finishes, with the first unlabelled bout selected.
   - Click a bout, or use the arrow keys or **◀ Prev** / **Next ▶**, to select it; the viewer moves to its first frame.
   - Click a label button to label the selected bout; the next bout is then selected.
     `[0] other` marks a bout that is none of your behaviours. Behaviours are numbered from 1: `[1] behaviour_1` and `[2] behaviour_2`
     are there by default, and a label you add under **Manage Labels** takes the next number (e.g. `swim` becomes `[3] swim`); the defaults stay until you remove them.
   - Or press the label's digit key while the Annotation panel has keyboard focus, e.g. after clicking the bout list.
     With the viewer focused, the digit keys keep their napari shortcuts.
   - **Manage Labels → Remove** removes the label chosen beside it; after you confirm, the bouts it labels become unlabelled.
     The other labels keep their numbers, so **Train Panel → Add numpy training folder…** sets *Num classes* to the highest label number + 1.
     It looks at all recordings of the folder and matches behaviours by name.
   - The **Ethogram** (`Plugins → PoseR`) shows the labels along the recording, by name, in its *Annotations* row. With several animals it shows the animal of the selected bout.

6. When all bouts are labelled: **Annotation Panel → Save Training Data (.npy)…**  
   → saves `<stem>_pose.npy`, `<stem>_labels.npy` and `<stem>_schema.json`, in `data/training/` unless you choose another name.  
   Frames outside every bout are saved as 0 (other); frames of bouts still unlabelled as -1, which training ignores.  
   With labelled bouts of several animals, each animal gets its own files, `<stem>_<animal>_pose.npy` and so on. An animal without labelled bouts is left out.

7. Move to the next file: **Data Panel → Next Pending ▶** or double-click the next entry.  
   Repeat steps 4–6 for each file.  
   Click **Mark Done** when a file is finished. It stays 🟢 done when you open it again, and skipped files come up again after the last one.

8. At any point: **Data Panel → Save Session** → `data/sessions/session.json`, or a name you choose.  
   The session keeps each file's bouts, the animal and label of each bout, and the label names.  
   Resume another day: **Load Session** restores them and opens the file that was active, with its video and pose; the Annotation panel lists its bouts again.

### Python API

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")

# Load pose data
coords = p.load("recording_01_DLC.h5")

# Detect bouts
bouts = p.detect_bouts(coords, fps=25)   # of the first animal; individual="name" takes another

# Preprocess into model-ready tensor
X = p.preprocess(coords, bouts)

# At this point you label X manually, then save
# (see W3 for training once you have labels)
```

---

## W2 — I need to run pose estimation first, then annotate

**You have:** Raw video files only.  
**You want:** Keypoint detections, then behaviour labels.

### Step A — Run YOLO11 pose estimation

```bash
# From the command line, PoseR wraps Ultralytics YOLO:
poser batch video1.mp4 video2.mp4 \
    --mode pose_estimation \
    --checkpoint yolo11m-pose.pt \
    --individuals 1 \
    --output pose_output/
```
`yolo11m-pose.pt` finds people. For animals give a PoseR model (`zeb.pt`, `fly3.pt`, `mouse7.pt` or `mouse13.pt`) or your own (W4).
All of them except your own are downloaded on first use.

Each video produces a PoseR-native file in `pose_output/`, for example `video1.mp4_poser_coords.h5`.

### Step B — View and annotate

Continue from **W1** using the generated `.h5` files.  
PoseR does not look for the video by itself; W1 says how to show it. In the napari workflow below, video and pose stay together.

### napari GUI (combined)

1. **Data Panel → Add Video(s)…** — select your videos.
2. Open **Inference Panel → Pose Estimation**, and choose a *Pretrained model* or **Browse for custom .pt…**.
3. Click **▶▶ Run pose estimation (all session videos)** and choose the folder to save into.
4. Each pose file is linked to its video. **Activate** an entry in the Data Panel to see both.
5. Continue to **Analysis Panel** for bout detection → **Annotation Panel** for labelling.

### Python API

```python
from poser import PoseR, BatchJob
from poser.training.config import TrainingConfig

cfg = TrainingConfig.from_yaml("decoder_config.yml")

job = BatchJob(
    pose_files=[],           # empty — video mode
    video_files=["v1.mp4", "v2.mp4"],
    mode="pose_estimation",
    checkpoint="yolo11m-pose.pt",
    config=cfg,
    output_dir="pose_output/",
)
results = job.run()
```

---

## W3 — I want to train a behaviour decoder from my annotations

**You have:** Files labelled in napari (W1 or W6): their `*_pose.npy`, `*_labels.npy` and `*_schema.json`, or a session in which they are marked done.  
`*_classification.h5` files saved from Python (W6) work too.  
**You want:** A trained `.ckpt` model checkpoint.

### napari GUI

1. **Train Panel → Add numpy training folder…** — the folder of the files from **Save Training Data** — or **Use session files (done only)**,
   which saves the labelled bouts of the files marked done to `data/training/` and names the files it cannot use.  
   **Add labelled HDF5 files…** takes `*_classification.h5` files and the `classification_frames.h5` of **Save Current Frame** (Analysis Panel).
2. Optionally browse for a `decoder_config.yml` to change architecture / hyperparameters.
   PoseR fills in *Max epochs*, *Num classes* and *Run name* if the file names them.
3. Check *Max epochs*, *Num classes* and *Run name*; what you see in the boxes is what is used.
4. Click **▶ Start Training**.  
   A live log streams subprocess output into the panel.  
   The napari GUI stays fully responsive throughout.
5. When complete, the best checkpoint path is printed in the log.  
   Checkpoints are saved to `data/runs/<run_name>/checkpoints/best-*.ckpt`.

### CLI

```bash
# Single command — all defaults from decoder_config.yml
# The *_labels.npy and *_schema.json files must be in the same folder as the *_pose.npy files
poser train day1_pose.npy day2_pose.npy \
    --config decoder_config.yml \
    --epochs 200 \
    --name zebrafish_v1
```

### Python API

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")

# Launches training as a subprocess — GUI / notebook stays responsive
p.train(
    files=["day1_pose.npy", "day2_pose.npy"],
    epochs=200,
    run_name="zebrafish_v1",
    blocking=True,   # set False to run in background
)
```

### Tuning the config

Edit `decoder_config.yml` (or use `poser init` to regenerate it):

```yaml
model:
  architecture: st_gcn_3block
  layout: zebrafish          # skeleton name
  num_class: 4               # "other" counts as one
  num_nodes: 9

data:
  center_node: 5             # body point that is moved to the middle
  head_node: 0               # body point that is turned to point up
  fps: 25
  T: 100                     # clip length (frames)
  T2: 100                    # padded length fed to model
  C: 3                       # channels: 2=xy only, 3=xy+confidence

trainer:
  max_epochs: 200
  batch_size: 32
  val_split: 0.2
  early_stopping_patience: 20

optimiser:
  learning_rate: 0.001
  auto_lr: false             # set true to run LR-finder

behaviour_schema:            # the names used in the Annotation Panel
  labels:
    0: other                 # every frame outside a bout
    1: swim
    2: freeze
    3: turn
```

Body points are counted from 0. If you write neither `center_node` nor `head_node`, both come from the skeleton;
if both are the same point, the animals are not turned.  
For `*_pose.npy` files you can leave `behaviour_schema` out: the names then come from the recordings.

---

## W4 — I want to fine-tune a pose estimation model for my species

**You have:** A pre-trained YOLO11 pose model (e.g. `yolo11m-pose.pt`, or a PoseR species release such as `zeb.pt`) and a small set
of manually annotated images (or frames exported from videos).  
**You want:** A species-specific YOLO model that detects *your* keypoints.

### Step A — Export labelled frames from napari

In **Analysis Panel**:

1. Load your video and navigate to a representative frame using the viewer slider.  
   With a pose file, move wrong points to the right place; a hidden body point is saved as not visible.  
   Without one, add a new Points layer in napari and click the body points, always in the same order.
2. **Export Frame for Finetuning → Format: YOLO (pose estimation)**.
3. Click **Save Current Frame…** and choose an output directory (the dialog opens on `data/frames/`).  
   This saves the image and a YOLO-format `.txt` label file.  
   If no animal was found in the frame, the label file is empty, and YOLO learns the frame as an example without an animal.
4. Repeat for 50–300 frames covering diverse poses.

### Step B — Fine-tune

```bash
poser finetune exported_frames/ \
    --weights yolo11m-pose.pt \
    --keypoints 9 \
    --epochs 50 \
    --batch 16
```
The new model is `data/finetune/run/weights/best.pt`; a second run goes to `run-2`.

Or in Python:

```python
from poser.training.finetune_yolo import finetune_yolo

run_dir = finetune_yolo(
    images_dir="exported_frames/",
    base_weights="yolo11m-pose.pt",
    num_keypoints=9,        # must match your skeleton
    epochs=50,
    freeze_backbone=True,   # only fine-tune the head
)
print("Best weights:", run_dir / "weights/best.pt")
```

### Tips
- Start with `freeze_backbone=True` (faster, fewer data needed).
- If accuracy plateaus, set `freeze_backbone=False` (in Python only) for a second longer run.
- Export frames from multiple lighting conditions and body orientations.
- Aim for balanced keypoint visibility across frames.

---

## W5 — I want to extract swim bouts and save raw trajectories

**You have:** A DLC / SLEAP `.h5` file for a zebrafish (or other species).  
**You want:** A CSV / HDF5 of bout start/end times and raw trajectories
for downstream kinematic analysis — *without* running a classifier.

### Python API

```python
from poser import PoseR
from poser.core.io import read_coords, save_coords_to_h5
import pandas as pd

# Load. In DeepLabCut files, clean=True replaces points with a confidence
# below 0.6 by a line between the good points before and after them
coords = read_coords("fish01_DLC.h5", clean=True, confidence_threshold=0.6)

# Extract bout timings of the first animal
bouts = PoseR().detect_bouts(
    coords,
    center_node=5,   # zebrafish: the middle of the body
    fps=25,
)

print(f"Detected {len(bouts)} bouts")

# Save bout table to CSV
df = pd.DataFrame([
    {"start": b["start"], "end": b["end"], "duration_frames": b["end"] - b["start"]}
    for b in bouts
])
df.to_csv("bouts_fish01.csv", index=False)

# Save trajectory HDF5 (coords only, no labels): fish01.mp4_poser_coords.h5
save_coords_to_h5(coords, video_file="fish01.mp4")
```

### CLI (batch across a folder)

```bash
poser batch *.h5 \
    --mode behaviour \
    --checkpoint my_decoder.ckpt \
    --output bout_output/
```
This command cannot run without a decoder, because it labels the bouts too.  
Each file gets a `bout_output/<stem>_bouts.csv` (animal, start, end, label), and all files together one `batch_manifest.csv`.

---

## W6 — I want to define behaviours manually (no automatic detection)

**You have:** A video with pose data loaded in napari.  
**You want:** Full control over exactly which frames constitute each bout —
e.g. for subtle behaviours that automated variance detection misses.

### napari GUI (Manual Bout Definition — Feature 5)

1. Load your pose file and video (**Data Panel**).
2. Open **Analysis Panel → Manual Bout Definition**.
3. Scrub the viewer's frame slider to the first frame of a behaviour.
4. Click **Set Start**.  
   The panel shows `Range: <frame> to —`.  
   Read the frame number from *Current frame* in the panel. Without a video, the number under the viewer can be lower.
5. Scrub to the last frame of the behaviour.
6. Click **Set End → Add Bout**.  
   The bout is appended to the detected bout list.
7. Repeat for every behaviour instance.
8. Switch to **Annotation Panel** — your manually drawn bouts appear in the list.
9. Assign labels and save the training data as in W1.

### Python API

```python
import tables
from poser.core.bout_detection import manual_bout
from poser.core.io import read_coords, save_to_h5

coords = read_coords("recording.h5")
animal = next(iter(coords))   # the name of the first animal

# Define bouts by hand — start and end are frame indices, end is one past the last frame
bouts = [
    manual_bout(start=120,  end=250,  coords_data=coords, individual_key=animal),
    manual_bout(start=480,  end=610,  coords_data=coords, individual_key=animal),
    manual_bout(start=1050, end=1180, coords_data=coords, individual_key=animal),
]

# Assign labels — to train on them, list the same names in behaviour_schema (W3)
for bout, name in zip(bouts, ["swim", "freeze", "swim"]):
    bout["classification"] = name

# Save as recording.mp4_classification.h5
class LabelTable(tables.IsDescription):
    number = tables.Int32Col()
    classification = tables.StringCol(32)   # names of up to 32 letters
    n_nodes = tables.Int32Col()
    start = tables.Int32Col()
    stop = tables.Int32Col()

save_to_h5(
    classification_data={animal: dict(enumerate(bouts))},
    video_file="recording.mp4",
    n_nodes=9,
    behaviour_schema=LabelTable,
)
```

---

## W7 — I have pre-trained pose + behaviour models; I want to analyse a dataset

**You have:** A batch of videos, a YOLO pose `.pt`, and a behaviour decoder `.ckpt`.  
**You want:** Behaviour predictions for every individual in every video, with minimal effort.

### Two commands (CLI)

```bash
# 1. Find the poses, of at most 2 animals per frame
poser batch videos/*.mp4 \
    --mode pose_estimation \
    --checkpoint my_pose.pt \
    --individuals 2 \
    --output poses/

# 2. Label the bouts of every animal
poser batch poses/*.h5 \
    --mode behaviour \
    --checkpoint my_decoder.ckpt \
    --output results/
```

The decoder's own settings are used. The frame rate comes from `fps` in `decoder_config.yml`, if that file is in the folder;
decoders trained with earlier versions also need its `T`.

Output per video:

```
results/
  video1.mp4_poser_coords_bouts.csv   ← animal / start / end / label
  ...
  batch_manifest.csv                  ← summary table (pose_file, video_file, output, status, error)
```

### napari GUI

1. **Data Panel → Add Folder of Pose Files…** (or **Add Video(s)…** and pose estimation first, see W2).
2. **Inference Panel → Behaviour Decoding → Browse for checkpoint (.ckpt)…** → select your decoder.
3. **▶▶ Predict behaviours (all session files)** — a progress bar tracks each file.
4. Choose the folder to save into (the dialog opens on `data/predictions/`); results stream into the log.
5. To label a file's bouts from its predictions: activate it, detect its bouts in the **Analysis Panel**,
   click **▶ Predict behaviours (active file)**, then **Annotation Panel → Label bouts from predictions** (see W9).
   Decoder labels never overwrite hand labels. In a file with several animals these are the predictions of the first one.

### Python API

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")

results = p.batch(
    pose_files=["fish01.h5", "fish02.h5", "fish03.h5"],
    checkpoint="zebrafish_decoder_v2.ckpt",
    output_dir="results/",
)

for r in results:
    if r.success:
        print(r.pose_path, r.output_path)   # the table with the bouts
```

---

## W8 — Full pipeline: pose → annotate → train → deploy

This is the complete end-to-end workflow for a new species or context.

```
Day 1: Collect raw videos
         │
         ▼
poser batch videos/*.mp4 --mode pose_estimation --checkpoint yolo11m-pose.pt
         │
         ▼
Day 2: Review and annotate in napari (W1)
  · Load pose files into Session
  · Detect bouts, label 200–500 examples across conditions
  · Save Training Data (*_pose.npy files)
         │
         ▼
Day 3: Train decoder (W3)
poser train annotations/*_pose.npy --epochs 200 --name v1 --output runs
         │
         ▼
Day 4: Evaluate
poser predict new_recording.h5 --checkpoint runs/v1/checkpoints/last.ckpt
         │
         ├── Good enough → deploy to full cohort (W7)
         │
         └── Needs more data → add annotations → retrain (W9)
```

### Iterative refinement loop

```bash
# Iteration 1: train on 200 examples
poser train batch1_pose.npy --name v2 --epochs 100 --output runs

# Inspect errors
poser predict validation.h5 --checkpoint runs/v2/checkpoints/last.ckpt

# Add 100 more hard examples in napari, save batch2_pose.npy
# Iteration 2
poser train batch1_pose.npy batch2_pose.npy --name v3 --epochs 150 --output runs
```

`--output runs` saves into `runs/` in the current folder. `last.ckpt` is the decoder after the last epoch. The best one is the `best-*.ckpt` file that training names at the end.  
Give every training its own `--name`. With a name used before, the new decoder is saved as `last-v1.ckpt`, and `last.ckpt` stays the old one.  
To score a decoder in napari, open the **Metrics** panel first, then predict a recording that you labelled yourself (W7),
choose its `<stem>_labels.npy` as *Hand labels* and click **Score**.

---

## W9 — Active learning: use a weak model to pre-label, then correct

**Goal:** Minimise manual annotation time by letting an initial model pre-label new data
and only correcting its mistakes.

### Python API

```python
from pathlib import Path
from poser import PoseR, SessionManager

p = PoseR(config="decoder_config.yml")

# 1. Load new recording
coords = p.load("new_fish.h5")
bouts   = p.detect_bouts(coords)

# 2. Pre-label with weak model
predictions = p.predict(
    coords_data=coords,
    checkpoint="weak_model_v1.ckpt",
)
# predictions = {frame: predicted_label, ...}, for every frame

# 3. Attach predictions to bouts for review: the label in the middle of each bout
for b in bouts:
    b["label"] = predictions.get((b["start"] + b["end"]) // 2, -1)
    b["label_source"] = "decoder"

# 4. Save pre-labelled bouts → open in napari to correct
session = SessionManager()
session.behaviour_labels = {0: "other", 1: "swim", 2: "freeze"}   # the classes of the weak model
entry = session.add(Path("new_fish.h5").resolve(), Path("new_fish.mp4").resolve())
entry.bouts = bouts
session.save("new_fish_session.json")

# 5. Open in napari: Data Panel → Load Session, then double-click the file.
#    The Annotation Panel shows pre-filled labels
#    Correct any errors, save the training data, add to training set
```

### napari GUI flow

1. Activate the new file (**Data Panel**) and detect its bouts (**Analysis Panel**).
2. **Inference Panel → Behaviour Decoding**: browse for the weak model's checkpoint, then click **▶ Predict behaviours (active file)**.
3. **Annotation Panel → Label bouts from predictions**: each bout of the first animal in the file without a hand label gets the class predicted
   most often across its frames. The list shows it as e.g. `[forward, decoder]`, and the statistics line
   counts decoder labels apart, e.g. `12/83 labelled (9 by decoder)`.
   - Class names stored in the checkpoint map to labels by name: `other` is label 0, a name already in the label map keeps its index, and new names are added as labels.
     A checkpoint with no class names labels class *c* as label *c*, adding `class_c` for an index with no label.
   - Open the Annotation Panel before you predict: it does not receive predictions made earlier.
   - The predictions belong to the active file: activating another file turns the button off until you predict again.
4. Cycle through the bouts and correct wrong ones with a label button or digit key. A corrected label is a hand label:
   decoder labels never overwrite hand labels, and labelling from predictions again replaces only the decoder's own.
5. **Save Training Data (.npy)…** and add the corrected file to your next training run.

---

## W10 — Cross-species transfer: adapt a zebrafish model to mouse

ST-GCN learns motion patterns that are partly species-agnostic.  
A zebrafish model fine-tuned on a small amount of mouse data often outperforms
training from scratch.

### Define the mouse skeleton first

`mouse1` is built in; for a skeleton of your own see §6.

```bash
poser skeleton info mouse1
```

### Transfer training

```yaml
# mouse_config.yml
model:
  architecture: st_gcn_3block
  layout: mouse1
  num_class: 3
  num_nodes: 13

trainer:
  max_epochs: 100
  batch_size: 16
```

```bash
# Train on the mouse data
poser train mouse_pose.npy \
    --config mouse_config.yml \
    --name mouse_v1
# (Checkpoint initialisation from a zebrafish .ckpt is on the roadmap — see §8)
```

---

## W11 — Batch analysis: process a whole experimental cohort overnight

```powershell
# 1. Prepare a file list
Get-ChildItem D:\experiment\*.h5 | Select-Object -ExpandProperty FullName > filelist.txt

# 2. Run overnight
poser batch (Get-Content filelist.txt) `
    --checkpoint models/zebrafish_v3.ckpt `
    --config decoder_config.yml `
    --output results/

# 3. Next morning — summary in batch_manifest.csv
```

Results directory layout:

```
results/
  fish001_trial1_bouts.csv  ← one row per bout: animal, start, end, label
  fish001_trial2_bouts.csv
  ...
  batch_manifest.csv        ← one row per file: pose_file, video_file, output, status, error
```

### Python

```python
from poser.core.batch import BatchJob
from poser.training.config import TrainingConfig
from pathlib import Path

cfg  = TrainingConfig.from_yaml("decoder_config.yml")
files = list(Path("data/").glob("*.h5"))

job = BatchJob(
    pose_files=files,
    mode="behaviour",
    checkpoint=Path("models/zebrafish_v3.ckpt"),
    config=cfg,
    output_dir=Path("results/"),
    progress_callback=lambda d, t, p: print(f"[{d}/{t}] {p}"),
)
results = job.run()
```

---

## W12 — Python / notebook API (no GUI required)

PoseR works entirely without napari for scripting and HPC use.

```python
from poser import PoseR, list_skeletons, get_skeleton
from poser.training.config import TrainingConfig

# Inspect available skeletons
print(list_skeletons())
# ['coco', 'drosophila', 'mouse1', 'mouse2', 'ntu_rgbd', 'openpose',
#  'zeb60fps', 'zebrafish', 'zebrafishlarvae']

skel = get_skeleton("zebrafish")
print(skel.node_names)

# Full pipeline in ~10 lines
p = PoseR(config="decoder_config.yml")

coords   = p.load("fish01_DLC.h5")
bouts    = p.detect_bouts(coords, method="orthogonal")
X        = p.preprocess(coords, bouts)

# (assume you already have a trained model)
preds    = p.predict(coords_data=coords, checkpoint="v3.ckpt")
print(preds)   # {frame: label, ...}
```

### Jupyter notebook tip

```python
# Non-blocking training in a notebook kernel
proc = p.train(
    files=["labelled_pose.npy"],
    epochs=200,
    blocking=False,   # returns immediately
)

# Do other analysis while training runs
import time
while proc.poll() is None:
    print("still training…")
    time.sleep(30)
print("Done, exit code:", proc.returncode)
```

---

## 4. CLI Reference

```
poser --help

Commands:
  train        Train a behaviour decoder from labelled pose files.
  predict      Run inference on a single pose file.
  batch        Batch process multiple files (pose estimation or behaviour).
  predict-npy  Run inference on a *_pose.npy file.
  finetune     Fine-tune a YOLO11 pose model on exported frames.
  install-torch  Install the PyTorch build that fits the graphics card.
  skeleton     Manage skeleton definitions.
    list         List all built-in and registered skeletons.
    info NAME    Show node names, edges, and centre/head for a skeleton.
    validate     Validate a custom skeleton YAML file.
  model        Manage model architectures.
    list         List registered architectures and discovered checkpoints.
    inspect      Show what a decoder checkpoint stores.
    repair       Add missing settings to an older decoder checkpoint.
  init         Scaffold a new project folder with a starter config.
```

**Common options**

| Flag | Default | Meaning |
|------|---------|---------|
| `--config` / `-c` | `decoder_config.yml` | Training configuration YAML |
| `--checkpoint` / `-w` | — | Model weights (`.ckpt` or `.pt`); `poser finetune` calls it `--weights` |
| `--output` / `-o` | a folder under `data/`, see [Where generated files are saved](#where-generated-files-are-saved) | Output directory or file |
| `--epochs` / `-e` | from config | Override `trainer.max_epochs` |
| `--name` / `-n` | `run_name` from config | Run sub-directory name |
| `--verbose` / `-v` | off | Enable DEBUG logging |

If the graphics card runs out of memory while decoding, start PoseR with `POSER_INFERENCE_BATCH_SIZE=16` or less (the default is 64).
`poser predict-npy` has its own option for this, `--batch 16`.

---

## 5. Configuration Reference

`decoder_config.yml` is the single source of truth for a PoseR experiment.
Generate a starter file with `poser init`, or load programmatically with
`TrainingConfig.from_yaml("decoder_config.yml")`.

```yaml
species: zebrafish                # informational tag

model:
  architecture: st_gcn_3block     # registered arch name
  layout: zebrafish               # skeleton registry key, or a list of edges such as [[0, 1], [1, 2]], counted from 0
  num_class: 4                    # number of behaviour classes, "other" included
  num_nodes: 9                    # must match skeleton
  in_channels: 3                  # 2=xy, 3=xy+confidence
  dropout: 0.5
  edge_importance_weighting: true

data:
  fps: 25
  T: 100                          # input clip length (frames)
  T2: 100                         # padded clip length
  C: 3
  M: 1                            # max individuals per frame
  denominator: 100.0              # used by T_method "window" only; not larger than fps
  confidence_threshold: 0.6       # points below it count as missing, and detected bouts with a lower median
                                  # are left out; 0 (the default) keeps everything
  center_node: 5                  # body point that is moved to the middle, counted from 0
  head_node: 0                    # body point that is turned to point up; not the same as center_node
                                  # leave out both lines to take them from the skeleton
  center_data: true
  align_data: true
  T_method: pad                   # "pad": clips of T frames, or "window": clips of 2 * int(fps / denominator)
  labels_to_ignore: []            # names of behaviours to leave out of training

trainer:
  max_epochs: 200
  batch_size: 32
  val_split: 0.2                  # fraction held out for validation
  early_stopping_patience: 20
  gradient_clip_val: 1.0
  precision: "32"                 # "16-mixed" for half-precision 
  seed: 42
  weighted_random_sampler: true   # show rare behaviours as often as common ones
  class_weights: null             # e.g. [1.0, 2.5, 1.0, 1.0]: one per class, above 0, on top of the sampler

optimiser:
  learning_rate: 0.001
  weight_decay: 0.0001
  scheduler: cosine               # "cosine", "step" (divided by 10 after each third of the epochs),
                                  # "reduce_on_plateau" (halved when the validation loss stops improving), or "none"
  warmup_epochs: 5                # used by "cosine" only
  auto_lr: false

augmentation:
  rotate: true
  rotate_max_deg: 30.0            # largest turn to either side, in degrees
  jitter: true
  jitter_sigma: 2.0               # largest shift of a body point, in pixels
  scale: true
  scale_range: [0.0, 3.0]         # smallest and largest factor
  shear: false
  shear_max: 1.0
  roll: false
  fragment: false

behaviour_schema:                 # the names used in the Annotation Panel (see W3)
  labels:
    0: other                      # every frame outside a bout
    1: swim
    2: freeze
    3: turn

output_dir: poser_runs            # not used by poser train, see --output
run_name: zebrafish_v1
```

---

## 6. Defining Custom Skeletons

Copy `src/poser/skeletons/TEMPLATE.yaml` and fill in your keypoints:

```yaml
name: my_fish                # unique name, lowercase
num_nodes: 7

node_names:
  - eye
  - head
  - pectoral
  - dorsal_fin
  - body_mid
  - peduncle
  - tail_tip

# 0-indexed [child, parent] pairs
edges:
  - [0, 1]
  - [1, 2]
  - [1, 3]
  - [3, 4]
  - [4, 5]
  - [5, 6]

center_node: 4
head_node: 0
partition_strategy: spatial   # "spatial", "distance", or "uniform"
```

**Validate it:**

```bash
poser skeleton validate my_fish.yaml
# Valid skeleton: my_fish  (7 nodes)
```

**Use it in your config:**

```yaml
model:
  layout: my_fish
  num_nodes: 7
```

Save the skeleton file next to `decoder_config.yml`, with a name that ends in `.yaml`. Its `name` must not be that of a
built-in skeleton or of another file in the folder.

**Register via package entry-point** (for distribution):

```ini
# setup.cfg / pyproject.toml
[options.entry_points]
poser.skeletons =
    my_fish = my_package.skeletons:MyFishSpec
```

---

## 7. Registering Custom Model Architectures

Sub-class `BasePoseModel` and decorate with `@register_model`:

```python
# my_package/my_arch.py
import torch
from poser.models.base import BasePoseModel
from poser.models.registry import register_model

@register_model("my_transformer", description="Pose Transformer encoder")
class PoseTransformer(BasePoseModel):
    MODEL_NAME    = "my_transformer"
    MODEL_VERSION = "1.0"

    def __init__(self, num_class=2, num_nodes=9, in_channels=3, **kwargs):
        super().__init__()
        self.encoder = torch.nn.TransformerEncoder(...)
        self.head    = torch.nn.Linear(256, num_class)

    def forward(self, x):
        # x: (N, C, T, V, M)
        ...
        return self.head(features)

    def training_step(self, batch, batch_idx):
        ...

    def configure_optimizers(self):
        ...
```

Register via entry-point so PoseR discovers it automatically:

```ini
[options.entry_points]
poser.models =
    my_transformer = my_package.my_arch:PoseTransformer
```

Use in config:

```yaml
model:
  architecture: my_transformer
```

This is for training. The Inference Panel, `poser predict` and `poser batch` decode with the built-in architecture only.

---

## 8. Suggested Additional Features & Roadmap

Based on the workflows above, the following features would significantly strengthen
the platform. They are presented in rough priority order.

### 🔴 High priority (missing functionality gaps)

| # | Feature | Motivation |
|---|---------|-----------|
| 8.1 | **Checkpoint warm-start / transfer learning** | Load pretrained zebrafish weights into a new-species model, freezing earlier graph conv layers. Currently each training run starts from scratch. Required for W10 to work efficiently. |
| 8.2 | **Confidence-based prediction filtering** | Add a `min_confidence` threshold to inference output. Only output labels where the softmax probability exceeds the threshold; flag the rest as `uncertain`. Crucial for deployment. |
| 8.3 | **Napari overlay of predicted labels on the video** | After inference, display colour-coded behaviour label as a `Text` or `Shapes` layer overlaid on the video. Currently predictions are saved to file and shown in the Ethogram. |
| 8.4 | **Bout detection parameter auto-tuning** | Given a known bout (manually drawn), optimise the threshold / FPS window to detect similar bouts in the same recording. Save per-recording parameters to the session. |
| 8.5 | **Multi-individual synchronised display** | When multiple individuals are in a video, show all `Points` layers simultaneously with per-individual colour coding, and detect bouts per-individual in one pass. |

### 🟡 Medium priority (workflow polish)

| # | Feature | Motivation |
|---|---------|-----------|
| 8.6 | **Automated report generation** | After analysis, generate a PDF / HTML report with per-individual bout histograms, prediction confusion matrix, and trajectory plots. `poser report results/` |
| 8.7 | **Semi-supervised annotation assist** | After labelling ~50 examples, train a quick weak model and surface its predictions alongside the bout list in napari so the user can accept or reject. |
| 8.8 | **NWB / BIDS export** | Export pose and behaviour labels in Neurodata Without Borders format for archiving and inter-operability with electrophysiology pipelines. |
| 8.9 | **Experiment tracking integration** | Optional `wandb` / `mlflow` logger passed to `PoseRTrainer`. One line in config: `logging: wandb`. |
| 8.10 | **Skeleton visualiser in napari** | A dedicated panel tab that renders the graph adjacency as a node-link diagram so users can visually verify their custom skeleton before running. |

### 🟢 Lower priority (nice-to-have)

| # | Feature | Motivation |
|---|---------|-----------|
| 8.11 | **Real-time inference during video playback** | Stream video frames → YOLO pose → behaviour decoder, display predicted label live. Useful for behavioural screens. |
| 8.12 | **Data augmentation preview widget** | Show the effect of each augmentation (rotate, jitter, scale) on a sample bout in the napari canvas before committing to a training run. |
| 8.13 | **Cross-validation training mode** | `poser train --cv 5` to run k-fold CV and report mean ± std accuracy. |
| 8.14 | **Behaviour ethogram export** | Timeline plot (individual × frame, coloured by predicted behaviour) exportable as SVG / PNG. |
| 8.15 | **REST API / headless server mode** | `poser serve --port 8080` exposes predict and batch endpoints over HTTP for HPC cluster integration. |

### Implementation notes for 8.1 (warm-start) — recommended next step

```python
# Proposed API addition to PoseRTrainer / api.py
p.train(
    files=["mouse_annotations.h5"],
    pretrained_checkpoint="zebrafish_v3.ckpt",
    freeze_layers=["st_gcn.0", "st_gcn.1"],  # freeze first 2 graph blocks
    epochs=100,
    run_name="mouse_transfer_v1",
)
```

Implementation: load checkpoint state-dict, skip head weights (mismatched `num_class`),
copy backbone weights, set `requires_grad=False` for specified layer names before fitting.  
Estimated complexity: ~30 lines in `training/trainer.py`.

### Implementation notes for 8.3 (label overlay)

After batch inference, create a napari `Labels` or coloured `Shapes` layer whose
segments span `[start, end]` in the time dimension, coloured by predicted class.
Map `behaviour_schema` colours to a fixed palette.  
Estimated complexity: ~50 lines in `_panels/inference_panel.py`.

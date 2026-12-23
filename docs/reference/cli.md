# Commands in the terminal

<!-- Written by docs/make_reference.py. Change docs/templates/cli.txt or the help texts in the code, not this page. -->

This page is for people who use PoseR in the terminal: it lists every `poser` command with all its options.

PoseR prints the same help for a command when you add `--help`, for example `poser train --help`.

## Options that many commands share

These options have the same meaning in every command that lists them under this name.

| Option | Meaning |
|-|-|
| `--config` or `-c` | The `decoder_config.yml` with the settings, see [Configuration](configuration.md) |
| `--checkpoint` or `-w` | The trained decoder. `poser batch --mode pose_estimation` takes a pose model here |
| `--output` or `-o` | Where the result is saved. Without it, PoseR uses a folder of its own, see [Where generated files are saved](file-formats.md#where-generated-files-are-saved) |
| `--epochs` or `-e` | The most rounds of training |
| `--verbose` or `-v` | Show more messages about what PoseR is doing |
| `--help` | Show the help of the command |

A short name can stand for something else in another command: `-n` is `--name` in `poser train` and `--individuals`
in `poser batch`.

## If the graphics card runs out of memory

`poser predict` and `poser batch` decode 64 clips at a time. If the graphics card has too little memory for that, set
the environment variable `POSER_INFERENCE_BATCH_SIZE` to 16 or less:

```console
$ export POSER_INFERENCE_BATCH_SIZE=16
```

In the Windows PowerShell, type `$env:POSER_INFERENCE_BATCH_SIZE = 16`. The Inference panel follows this variable
too, if you start napari from the same terminal. `poser predict-npy` has its own option for this, `--batch 16`.

## poser

PoseR - multi-species behaviour decoding from pose estimation data.

**Usage**:

```console
$ poser [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `install-torch`: Auto-detect CUDA and install the matching PyTorch build.
* `train`: Train a PoseR behaviour decoder from labelled pose files.
* `predict`: Run frame-by-frame behaviour inference on a single pose file.
* `predict-npy`: Run frame-by-frame behaviour inference on a `*_pose.npy` file.
* `batch`: Decode many pose files, or find the poses in many videos.
* `finetune`: Fine-tune a YOLO11 pose model on exported frames.
* `init`: Scaffold a new PoseR project directory with a starter config.
* `skeleton`: Manage skeleton definitions.
* `model`: Manage model architectures.

## poser install-torch

Auto-detect CUDA and install the matching PyTorch build.

Queries **nvidia-smi** to determine the installed CUDA version, then
installs `torch` and `torchvision` from the appropriate
PyTorch wheel index.  Falls back to CPU if no GPU is found.

**Usage**:

```console
$ poser install-torch [OPTIONS]
```

**Options**:

* `--cpu`: Force CPU-only install even if GPU detected.
* `--dry-run`: Print the install command without running it.
* `--help`: Show this message and exit.

## poser train

Train a PoseR behaviour decoder from labelled pose files.

**Usage**:

```console
$ poser train [OPTIONS] {files}...
```

**Arguments**:

* `files...`: HDF5 or `*_pose.npy` files to train on.  [required]

**Options**:

* `-c, --config <path>`: TrainingConfig YAML.  [default: decoder_config.yml]
* `-o, --output <path>`: Defaults to data/runs.
* `-e, --epochs <int>`: Override max_epochs.
* `-n, --name <str>`: Run name / sub-directory.
* `--num-class <int>`: Override model num_class.
* `--auto-lr`: Run LR-finder before training.
* `-v, --verbose`
* `--help`: Show this message and exit.

## poser predict

Run frame-by-frame behaviour inference on a single pose file.

**Usage**:

```console
$ poser predict [OPTIONS] {pose_file}
```

**Arguments**:

* `pose_file`: Input pose HDF5 or CSV file.  [required]

**Options**:

* `-w, --checkpoint <path>`: Model .ckpt / .pt file.  [required]
* `-o, --output <path>`: Output .json path. Defaults to data/predictions.
* `-i, --individual <str>`: Name of the animal to decode. Defaults to the first one in the file.
* `-v, --verbose`
* `--help`: Show this message and exit.

## poser predict-npy

Run frame-by-frame behaviour inference on a `*_pose.npy` file.

Loads the model architecture and hyperparameters directly from the
checkpoint (no extra config needed).  Produces a .npy array of
per-frame predicted class indices and a .csv with the columns frame and
predicted_label, for each animal in the file.

**Usage**:

```console
$ poser predict-npy [OPTIONS] {pose_file}
```

**Arguments**:

* `pose_file`: Input `*_pose.npy` file, shape (C, T, V, M).  [required]

**Options**:

* `-w, --checkpoint <path>`: Trained .ckpt file.  [required]
* `-o, --output <path>`: Output path. Defaults to data/predictions, with the names rec_predictions.npy and .csv for rec_pose.npy.
* `-b, --batch <int>`: Inference batch size.  [default: 64]
* `-d, --device <str>`: 'auto', 'cpu', 'cuda' or 'mps'.  [default: auto]
* `-v, --verbose`
* `--help`: Show this message and exit.

## poser batch

Decode many pose files, or find the poses in many videos.

**Usage**:

```console
$ poser batch [OPTIONS] {pose_files}...
```

**Arguments**:

* `pose_files...`: Pose files, or videos with --mode pose_estimation.  [required]

**Options**:

* `-m, --mode <str>`: 'behaviour' or 'pose_estimation'.  [default: behaviour]
* `-w, --checkpoint <path>`
* `-c, --config <path>`: Defaults to decoder_config.yml in this folder, if there is one.
* `-o, --output <path>`: Defaults to data/batch.
* `-n, --individuals <int>`: Most animals to find per frame with --mode pose_estimation. --mode behaviour decodes every animal in the file.  [default: 1]
* `-v, --verbose`
* `--help`: Show this message and exit.

## poser finetune

Fine-tune a YOLO11 pose model on exported frames.

**Usage**:

```console
$ poser finetune [OPTIONS] {images_dir}
```

**Arguments**:

* `images_dir`: YOLO-format training images directory.  [required]

**Options**:

* `-w, --weights <path>`: [default: yolo11m-pose.pt]
* `--val-dir <path>`
* `-k, --keypoints <int>`: [default: 9]
* `-e, --epochs <int>`: [default: 50]
* `-b, --batch <int>`: [default: 16]
* `--project <path>`: Defaults to data/finetune.
* `--name <str>`: [default: run]
* `-v, --verbose`
* `--help`: Show this message and exit.

## poser init

Scaffold a new PoseR project directory with a starter config.

**Usage**:

```console
$ poser init [OPTIONS] [project_dir]
```

**Arguments**:

* `project_dir`: Project directory to initialise.  [default: .]

**Options**:

* `-s, --species <str>`: [default: zebrafish]
* `-c, --classes <int>`: [default: 2]
* `--help`: Show this message and exit.

## poser skeleton

Manage skeleton definitions.

**Usage**:

```console
$ poser skeleton [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `list`: List all registered skeleton definitions.
* `info`: Show detailed information about a skeleton.
* `validate`: Validate a custom skeleton YAML file.

### poser skeleton list

List all registered skeleton definitions.

**Usage**:

```console
$ poser skeleton list [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

### poser skeleton info

Show detailed information about a skeleton.

**Usage**:

```console
$ poser skeleton info [OPTIONS] {name}
```

**Arguments**:

* `name`: Skeleton name (e.g. 'zebrafish').  [required]

**Options**:

* `--help`: Show this message and exit.

### poser skeleton validate

Validate a custom skeleton YAML file.

**Usage**:

```console
$ poser skeleton validate [OPTIONS] {yaml_path}
```

**Arguments**:

* `yaml_path`: Path to a skeleton YAML file.  [required]

**Options**:

* `--help`: Show this message and exit.

## poser model

Manage model architectures.

**Usage**:

```console
$ poser model [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `list`: List registered model architectures and discovered checkpoints.
* `inspect`: Show a decoder's architecture and whether it describes itself.
* `repair`: Embed a decoder's preprocessing settings into the checkpoint.

### poser model list

List registered model architectures and discovered checkpoints.

**Usage**:

```console
$ poser model list [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

### poser model inspect

Show a decoder's architecture and whether it describes itself.

**Usage**:

```console
$ poser model inspect [OPTIONS] {checkpoint}
```

**Arguments**:

* `checkpoint`: Path to a .ckpt decoder.  [required]

**Options**:

* `--help`: Show this message and exit.

### poser model repair

Embed a decoder's preprocessing settings into the checkpoint.

Several released decoders stored only "hparams", so loading them falls
back to defaults that do not match how they were trained. This writes a
copy carrying the architecture read from the weights plus the data_cfg
taken from decoder_config.yml, so it loads correctly with no outside
context.

**Usage**:

```console
$ poser model repair [OPTIONS] {checkpoint}
```

**Arguments**:

* `checkpoint`: Decoder to repair.  [required]

**Options**:

* `-c, --config <path>`: decoder_config.yml.  [required]
* `-o, --output <path>`: Defaults to data/models/&lt;checkpoint&gt;.repaired.ckpt.
* `--help`: Show this message and exit.

# Files that PoseR reads and writes

This page is for everybody who wants to know which files PoseR can open, where it saves its own files, and what is
inside them.

Frames, body points and label numbers are counted from 0. The `end` of a bout is the first frame after it.

Many of these files hold an *array*, a block of numbers. Its shape says how many numbers there are in each direction.
Python opens `.npy` and `.h5` files. A spreadsheet program opens `.csv` files.

## Files that PoseR reads

| What | Files | Where you use it |
|-|-|-|
| Pose file from DeepLabCut | `.h5`, `.hdf5` or `.csv`, with one or several animals | **Data** panel, `poser predict`, `poser batch`, Python |
| Pose file from SLEAP | The analysis `.h5`, with `tracks` and `point_scores` | The same |
| Pose file from PoseR | `.h5`, see [below](#pose-files) | The same |
| Video | `.mp4`, `.avi`, `.mov`, `.mkv` | **Data** panel, `poser batch --mode pose_estimation`, Python |
| TIFF stack | `.tif`, `.tiff` with one grey or RGB picture per frame | The same |
| Zarr video | A folder with the ending `.zarr` that holds one array | The same |
| Pose model, which finds body points | YOLO pose weights, `.pt` | **Inference** panel, `poser batch --mode pose_estimation`, `poser finetune` |
| Decoder, which recognises behaviours | A `.ckpt` file that a PoseR training saved | **Inference** and **Metrics** panels, `poser predict`, `poser predict-npy`, `poser batch`, Python |
| Training data | `*_pose.npy` with its `*_labels.npy`, `*_classification.h5`, `classification_frames.h5` | **Train** panel, `poser train`, Python; `*_pose.npy` also in `poser predict-npy` |
| Labels and predictions | `*_labels.npy`, `*_predictions.npy` | **Ethogram** and **Metrics** panels |
| Session | `.json`, see [below](#sessions) | **Data** panel, **Load Session** |
| Masks, the outlines of animals | Images with numbers in their names, `.png` or `.tif`, one `.tif` that holds all images, or one `.npz` file per animal, see [below](#named-animals) | **Identity** panel |
| Settings | `decoder_config.yml`, see [Configuration](configuration.md) | **Train** panel, `poser train`, `poser batch`, Python |
| Skeleton | `.yaml`, see [Skeletons](skeletons.md) | Next to `decoder_config.yml` |

PoseR recognises the kind of a pose file from its content. `poser batch` and `read_coords` in Python make one exception:
they read every file with `poser_coords` in its name or folder as a PoseR file. PoseR takes the names of the animals
from DeepLabCut files, or `individual1` if there are none. The animals of a SLEAP file are called `ind1`, `ind2` and so
on.

The array in a zarr video has one of these shapes: (frames, height, width), (frames, height, width, colours) or
(frames, cameras, height, width, colours).

## Where generated files are saved

PoseR has one data folder, with a subfolder for each kind of file:

- If you installed PoseR as a package, it is `.poser/data` in your home folder. On a Mac, folders with a dot in
  front are hidden: press Shift, Command and the dot key in the Finder to see them.
- If you run PoseR from a copy of its repository, it is `data` in that copy.

To use another folder, set the environment variable `POSER_DATA_DIR` before you start napari or a `poser` command:

```bash
export POSER_DATA_DIR=~/poser-results
```

In the Windows PowerShell, type `$env:POSER_DATA_DIR = "D:\poser-results"`. The setting is gone when you close the
terminal.

When you save a file in napari, the dialog starts in the folder of this table, and you can choose another one. Two
buttons in the **Train** panel do not ask: **Use session files (done only)** and **▶ Start Training**. In the terminal,
`--output` chooses another place (`--project` for `poser finetune`).

`<video>` is the full name of the video, so `fish01.mp4` gives `fish01.mp4_poser_coords.h5`. `<recording>` is the name of
the pose file without its ending.

| File | Saved by | Subfolder |
|-|-|-|
| `<video>_poser_coords.h5` | **Inference** panel, Pose Estimation | `pose` |
| `<video>_identity_poser_coords.h5` and `.csv` | **Identity** panel | `pose` |
| `<recording>_predictions.npy` and `.csv` | **Inference** panel, Behaviour Decoding; `poser predict-npy` | `predictions` |
| `<recording>.predictions.json` | `poser predict` | `predictions` |
| `<recording>_pose.npy`, `_labels.npy`, `_schema.json` | **Annotation** panel, **Train** panel | `training` |
| `images` and `labels`, or `classification_frames.h5` | **Analysis** panel, **Save Current Frame…** | `frames` |
| `<predictions>_confusion_matrix.png`, and two tables with the same name and `_metrics.csv` or `_matrix.csv` at the end | **Metrics** panel. Without `<predictions>_` if they came from the **Inference** panel | `metrics` |
| `session.json` | **Data** panel, **Save Session** | `sessions` |
| A folder with the name of the run | **Train** panel, `poser train`, `PoseR.train()` | `runs` |
| `<recording>_bouts.csv`, `batch_manifest.csv` | `poser batch`, `PoseR.batch()` | `batch` |
| `<video>_poser_coords.h5`, `batch_manifest.csv` | `poser batch --mode pose_estimation` | `batch` |
| A folder with the name of the run | `poser finetune` | `finetune` |
| `<decoder>.repaired.ckpt` | `poser model repair` | `models` |
| `poser.log` | Every panel | `logs` |

If a recording has several animals, the predictions are saved once per animal, with the name of the animal in the file
name: `<recording>_<animal>_predictions.npy`. Training data is saved in the same way if several animals have labelled
bouts. `poser predict` saves one animal: the first one, or the one that you name with `--individual`.

## Pose files

`<video>_poser_coords.h5` is an HDF5 file with one group per animal, for example `ind1`. A group is like a folder
inside the file. Each group holds one array, `coords`, with the shape (3, body points, frames). The 3 are x, y and the
confidence, which says from 0 to 1 how sure the pose model was. x and y are pixels of the video. A frame in which the
animal was not found holds NaN, which means "no number".

`read_coords` opens this file and all other pose files in the same way, see [Python](python-api.md#open-a-pose-file).

## Training data

The three files of a recording belong together and have to stay in the same folder.

| File | Content |
|-|-|
| `<recording>_pose.npy` | An array with the shape (3, frames, body points, 1). The 3 are x, y and the confidence, the 1 is the animal |
| `<recording>_labels.npy` | One whole number per frame: 1 and up for a behaviour, 0 for `other`, which is also every frame outside a bout, and -1 for a bout without a label. Training leaves out frames with -1 |
| `<recording>_schema.json` | The names of the numbers, for example `{"0": "other", "1": "swim"}` |

`<name>_classification.h5` is written from Python by `save_to_h5`. It has one group per animal. A group holds one array
per bout, with the columns frame, y, x and confidence and one row per body point and frame, and the table `labels` with
the columns `number`, `classification`, `n_nodes`, `start` and `stop`.

**Save Current Frame…** in the **Analysis** panel writes one of two things:

- **YOLO (pose estimation)**: a picture `images/<recording>_<frame>.png` and a text file with the same name in `labels`. The
  text file has the box around the animal and its body points, as YOLO reads them. It is empty if there is no animal.
- **Classification (behaviour)**: one more frame in `classification_frames.h5`. The array `frame_000000` holds x, y and
  confidence of every body point. The table `frames` holds the columns `label` (the number of the behaviour), `source_file`
  and `frame_idx`.

## Predictions

| File | Content |
|-|-|
| `<recording>_predictions.npy` | One whole number per frame: the behaviour that the decoder found |
| `<recording>_predictions.csv` | The same with the columns `frame` and `predicted_label` |
| `<recording>.predictions.json` | The same as `{"0": 1, "1": 1, …}`, frame first. **Export predictions (JSON)…** in the **Inference** panel writes the same content |

## Bouts of a batch

`<recording>_bouts.csv` has one row per bout:

| Column | Content |
|-|-|
| `animal` | The name of the animal in the pose file |
| `start`, `end` | The first frame of the bout, and the first frame after it |
| `label` | The behaviour that the decoder found, as a number |
| `behaviour` | Its name. This column is missing if the decoder does not store names |

`batch_manifest.csv` has one row per input file:

| Column | Content |
|-|-|
| `pose_file`, `video_file` | The input |
| `output` | The file with the result. It is empty if the file failed, or if no bout was found |
| `status` | `ok` or `error` |
| `error` | What went wrong |

## Scores

The **Metrics** panel saves the confusion matrix, which shows how often each behaviour was taken for another one, as a
picture `<name>.png`, and two tables:

- `<name>_metrics.csv` with one row per behaviour. `precision` is the share of right ones among the bouts that the decoder
  gave this behaviour. `recall` is the share of its bouts that the decoder found. `f1` joins the two in one number.
  `support` is the number of its bouts in the hand labels. The last two rows hold, in the column `f1`, the accuracy (the
  share of right bouts) and the balanced accuracy (the average recall of all behaviours).
- `<name>_matrix.csv` with one row per true behaviour and one column per predicted behaviour.

## Sessions

`session.json` is a text file. It does not hold the poses or the videos, only where they are. If you move them, PoseR
does not find them any more.

| Key | Content |
|-|-|
| `entries` | The recordings, each with `pose_path`, `video_path`, `status` (`pending` or `done`), `bouts` and `meta` |
| `active_idx` | The number of the active recording, or `null` |
| `behaviour_labels` | The behaviours of the **Annotation** panel, for example `{"0": "other", "1": "swim"}` |

A bout has a `start` and an `end`. It can also have a `label`, an `individual` (the name of the animal) and a
`label_source`: `hand` if a person gave the label, `decoder` if a decoder did. What you did in the **Identity** panel is
in `meta`, under `identity`: the names of the animals, your examples and the nests.

## Named animals

The **Identity** panel saves a pose file with the three body points head, centre and tail, and a table beside it. The
table has one row per outline:

| Column | Content |
|-|-|
| `frame` | The frame of the video |
| `animal` | The name, or nothing if the outline has no name |
| `confidence` | From 0 to 1, and 1 for a name that you gave. A higher number means a surer name, but it is not the chance that the name is correct |
| `head_confidence` | From 0.5 to 1: how clear it is which end is the head |
| `head_x`, `head_y`, `centre_x`, `centre_y`, `tail_x`, `tail_y` | The place in pixels of the video |

The panel reads **masks** from PNG or TIFF images. Every mask image is a file of its own, and PoseR sorts them by their names, or one
TIFF file holds all of them. In an image, every animal has its own number, and the background is 0. Images in which every animal has its
own colour on black work, too. Save them without smooth edges, and never as JPEG: every shade would count as another animal, so PoseR
refuses such images. The first image belongs to the first frame of the video, and the others follow at equal distances until the end.

It also reads `.npz` files with these arrays, for one animal each:

| Array | Content |
|-|-|
| `frame_ids` | The numbers of the mask images in which the animal is visible |
| `packed_masks` | One row per visible image, from `np.packbits(..., bitorder="little")` |
| `mask_shape` | Height and width of a mask image |
| `metadata_json` | Text such as `{"nframes": 500, "frame_stride": 8}`: the number of mask images, and the video frames from one to the next |

## Trainings

The folder of a training holds:

- `checkpoints/best-epoch=….ckpt`, up to three decoders with the lowest loss, which is the error that training makes
  smaller. An epoch is one round of training. The number in the name counts from 0.
- `checkpoints/last.ckpt`, a copy of the newest of these. It is not always from the last epoch.
- A log with the numbers of every epoch: `lightning_logs/version_0/metrics.csv`, or files for TensorBoard in `version_0`
  if TensorBoard is installed.

If you train again with the same run name, the old files stay and the new ones get a number, for example `last-v1.ckpt`.

A decoder also stores the settings for preparing the poses and the names of the behaviours, if the training knew them.

## The log

Every panel writes down what its buttons did. If something goes wrong, `poser.log` in the subfolder `logs` helps to find
out why. PoseR keeps at most four files of 5 MB: `poser.log`, and the older `poser.log.1` to `poser.log.3`. The files hold
the names and folders of your recordings, so look into them before you send them to somebody.

The terminal from which you started napari shows the more important messages. To see all of them there, set
`POSER_LOG_LEVEL` before you start napari:

```bash
export POSER_LOG_LEVEL=DEBUG
```

The `poser` commands write to the terminal only. Many of them show more with `--verbose`.

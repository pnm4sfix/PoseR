# Process many recordings

This guide is for people with a folder full of recordings and a trained decoder. At the end every recording has its labels: one
for every frame if you work in napari, or a table with one row for every bout if you use the terminal or Python.

## In napari

1. Open **Plugins → PoseR → PoseR — Data**, click **Add Video(s)…** and choose all your videos.
2. Open **Plugins → PoseR → PoseR — Inference** and choose a **Pretrained model** or **Browse for custom .pt…**.
   With several animals in a video, set **Max individuals** and **Inference mode** too ([Find poses](find-poses.md)).
3. Click **▶▶ Run pose estimation (all session videos)** and choose a folder. PoseR links each pose file to its video.
4. Change **Mode** to **Behaviour Decoding**.
5. Click **Browse for checkpoint (.ckpt)…** and choose your decoder.
6. Click **▶▶ Predict behaviours (all session files)** and choose a folder.

If you have pose files already, click **Add Folder of Pose Files…** in step 1. Then open the **PoseR — Inference** panel
and go on with step 4.

In napari you get a label for every frame, in `<name>_predictions.npy` and `.csv`. A recording with several animals gives one
pair of files per animal. The last line in the text field says how many files failed, and the lines above it say why. For a table
of bouts, use the terminal or Python.

## In the terminal

A **batch** is one command for many files. The first command finds the poses, of at most 2 animals per frame. The second one
finds the bouts of every animal and labels them. `my_pose.pt` stands for your pose model, the network that finds body points
([Find poses](find-poses.md)), and `my_decoder.ckpt` for [your decoder](train-a-model.md).

On a Mac or on Linux:

```bash
# 1. From videos to pose files
poser batch videos/*.mp4 \
    --mode pose_estimation \
    --checkpoint my_pose.pt \
    --individuals 2 \
    --output poses/

# 2. From pose files to labelled bouts
poser batch poses/*.h5 \
    --mode behaviour \
    --checkpoint my_decoder.ckpt \
    --output results/
```

On Windows, open the Anaconda PowerShell Prompt. There, a line goes on after the sign `` ` ``. This example takes all pose files of one folder:

```powershell
# 1. Write the names of the files into a list
Get-ChildItem D:\experiment\*.h5 | Select-Object -ExpandProperty FullName > filelist.txt

# 2. Label the bouts in every file of the list
poser batch (Get-Content filelist.txt) `
    --checkpoint my_decoder.ckpt `
    --config decoder_config.yml `
    --output results/
```

You can open `filelist.txt` in a text editor before the second step and delete the files that you do not want.

## What is written

```text
results/
  fish01_bouts.csv      one row per bout
  fish02_bouts.csv
  batch_manifest.csv    one row per file
```

A table has the name of its pose file. The first command above makes pose files like `fish01.mp4_poser_coords.h5`, so their
tables are called `fish01.mp4_poser_coords_bouts.csv`.

A table of bouts has the columns `animal`, `start`, `end` and `label`. `end` is one frame after the last frame of the bout. If
the decoder stores the names of its behaviours, there is also a column `behaviour`.

`batch_manifest.csv` has these columns:

| Column | Meaning |
|-|-|
| `pose_file` | The file that you gave to the command |
| `video_file` | The video, when PoseR looked for poses |
| `output` | The file that was written. Empty if the file failed or if no bouts were found |
| `status` | `ok` or `error` |
| `error` | What went wrong |

## Find the files that failed

A file that fails does not stop the others. At the end the terminal says how many files worked, for example
"58/60 files processed successfully." The names of the others are in `batch_manifest.csv`. Open it in Excel, or show only the
files that failed.

On a Mac or on Linux:

```bash
grep ",error," results/batch_manifest.csv
```

In PowerShell:

```powershell
Import-Csv results/batch_manifest.csv | Where-Object status -eq "error" | Format-List pose_file, error
```

Correct the problem and run the command again with only these files. Give it another `--output` folder, because every run writes
a new `batch_manifest.csv`.

## In Python

This does the second step for all pose files in the folder `poses`, prints the progress and names the files that failed.

```python
from pathlib import Path

from poser import BatchJob
from poser.training.config import TrainingConfig

job = BatchJob(
    pose_files=sorted(Path("poses/").glob("*.h5")),
    mode="behaviour",
    checkpoint="my_decoder.ckpt",
    config=TrainingConfig.from_yaml("decoder_config.yml"),
    output_dir="results/",
    progress_callback=lambda done, total, file: print(f"[{done}/{total}] {file}"),
)

for result in job.run():
    if not result.success:
        print(result.pose_path, result.error)
```

To put the bouts of all recordings into one table, go on with:

```python
import pandas as pd

tables = [
    pd.read_csv(file).assign(recording=file.name.removesuffix("_bouts.csv"))
    for file in sorted(Path("results/").glob("*_bouts.csv"))
]
pd.concat(tables).to_csv("all_bouts.csv", index=False)
```

## Good to know

- A batch does not use the settings of the **Analysis** panel. It always finds bouts with the method `orthogonal` and the
  [start value](extract-bouts.md#choose-the-settings) of its threshold, and keeps short and long bouts too.
- PoseR needs the frame rate to find bouts. It takes `fps` from `decoder_config.yml`, if that file is in the folder or you give it
  with `--config`. Otherwise it takes the one stored in the decoder. If there is none, it assumes 25 and says so.
- Decoders trained with earlier versions of PoseR also need the `T` of their `decoder_config.yml`.
- Two files with the same name in different folders cannot be in one batch, because their tables would have the same name.
  PoseR keeps the first one and marks the second one as `error`.
- If the graphics card runs out of memory, see [what to do](../reference/cli.md#if-the-graphics-card-runs-out-of-memory).

## Next

[Check how good the decoder is](check-a-decoder.md) or look up [all options of the command](../reference/cli.md#poser-batch)

# Train a decoder

This guide is for people who gave labels to bouts and want PoseR to recognise the same behaviours by itself. At the end you
have a **decoder**: a trained network, saved as a `.ckpt` file, that recognises your behaviours in new recordings.

![Choosing a folder with training data in the Train panel, starting a training, and its log until the end](../assets/demos/train-a-model.gif)
*Training a decoder with the files that were saved in [Label behaviours](annotate-behaviours.md). The training took 11 minutes and is shortened. Warnings of other packages are left out, and the names of folders are shortened. The window in which you choose the folder is not shown. PoseR 0.0.1b8.dev*

You need files from **Save Training Data (.npy)…** in the **Annotation** panel ([Label behaviours](annotate-behaviours.md)).
Recordings in the **Data** panel whose bouts have labels work too. Three files belong together:
`<name>_pose.npy`, `<name>_labels.npy` and `<name>_schema.json`. Keep them in one folder.

## In napari

Close the panels that are open, to make room. Then open **Plugins → PoseR → PoseR — Train**.

1. Click **Add numpy training folder…** and choose the folder with your training files. PoseR writes their names below the
   buttons and sets **Num classes**. Leave this number as it is.
2. Set **Max epochs**. An epoch is one round of training. If you leave the 200 that are there, the training can take hours,
   but it ends earlier when the decoder no longer gets better. The film trains 5 epochs.
3. Type a new **Run name**. The training is saved under this name.
4. Click **▶ Start Training**. At first, the **Training Log** shows long warnings of other packages, with words such as `nan`. You can
   ignore them. Wait for the first line that begins with `Epoch`. There is one after every epoch.
5. Wait for "Training completed successfully." Above it, after "Best checkpoint", you find the place and the name of your
   decoder. If you installed PoseR as a package, it is inside the folder `.poser` in your home folder. A Mac hides this folder: in a
   window for choosing files, press Shift, Command and the dot key, and you see it.

If your labelled recordings are in the session, mark them with **Mark Done** in the **Data** panel. Then click **Use session
files (done only)** in step 1 instead. PoseR saves the training files for you and names the recordings that it cannot use.

The training runs beside napari, so you can go on working in the window.

- **How long does it take?** Multiply the time of the first epoch by **Max epochs**. It does not take longer. In the film, each
  epoch took about two minutes, for a recording of 38,065 frames, on a laptop with a graphics processor that PoseR can use.
- **Does it learn?** Look at `val_acc` in the log. It is the score for clips, short stretches of your recordings, that were kept
  aside for checking. 1 is best.
  In the film it rose from 0.57 to 0.97. The finished decoder gave 60 of the 61 labelled bouts the same behaviour as the
  person. But this is the recording that it learned from, so [check your decoder](check-a-decoder.md) with another one.

## The panel

<img src="../assets/ui/train-panel.png" width="620" alt="The Train panel with numbers, and the log of a training with five epochs"><br>
*The Train panel after the training in the film. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Add labelled HDF5 files…** | Takes `*_classification.h5` files saved from Python, and the `classification_frames.h5` of the **Analysis** panel. |
| 2 | **Add numpy training folder…** | Takes every `*_pose.npy` in a folder that has its `*_labels.npy` beside it. |
| 3 | **Use session files (done only)** | Takes the labelled bouts of the recordings that are marked done. |
| 4 | **Browse config YAML…** | Loads a file with [more settings](#the-settings-that-matter-most). You can leave this out. |
| 5 | **Max epochs** | The most rounds of training. One round is called an epoch. |
| 6 | **Num classes** | The highest number of a behaviour, plus one for "other", which is number 0. If you removed behaviours in the **Annotation** panel, this is more than you have. That does no harm. |
| 7 | **Run name** | The name of the folder in which the decoder is saved. |
| 8 | **▶ Start Training** | Starts the training. **■ Stop** beside it ends the training early. |
| 9 | **Training Log** | Shows the progress, one line per epoch, and what went wrong. |

A new choice of files replaces the one before. What you see in the boxes 5 to 7 is used, also if the config says something else.
Only a **Num classes** that is too low for your labels is raised.

## In the terminal

Open a terminal and type `conda activate PoseR`. Go to the folder with your training files with the command `cd`, for example
`cd Documents/training`. In the Anaconda Prompt on Windows, write the command in one line, without the `\` signs.

```bash
poser train day1_pose.npy day2_pose.npy \
    --config decoder_config.yml \
    --epochs 200 \
    --name zebrafish_v1
```

All options are in [the list of commands](../reference/cli.md#poser-train).

## In Python

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")
p.train(
    files=["day1_pose.npy", "day2_pose.npy"],
    epochs=200,
    run_name="zebrafish_v1",
)
```

Python waits until the training has ended. With `blocking=False` it goes on at once.

## The settings that matter most

`poser init` writes a first `decoder_config.yml` into the folder you are in. `poser train` finds it there also without
`--config`. Open it in a text editor. These are the lines to check first:

```yaml
model:
  layout: zebrafish          # the skeleton: how the body points are connected
  num_nodes: 9               # the number of body points
  num_class: 4               # the number of behaviours, with "other"

data:
  fps: 25                    # frames per second of your videos
  T: 100                     # frames that the decoder sees around each frame
  T2: 100                    # clips are filled up to this length

trainer:
  max_epochs: 200
  val_split: 0.2             # the part of the clips that is kept for checking
  early_stopping_patience: 20
```

- The training stops before `max_epochs` if the result on the clips kept for checking (`val_loss`) has not become better for
  `early_stopping_patience` epochs.
- The order of the body points in your pose files must be the order in the [skeleton](../reference/skeletons.md).
- Without a config, PoseR connects every body point with every other one, and does not turn the animals to face the same way.

[Configuration](../reference/configuration.md) explains every setting.

## From raw videos to your own decoder

This is the whole way with commands, for a folder `videos` and a pose model `my_pose.pt` for your animal
([Find poses](find-poses.md) lists the ones that PoseR has). Only the labels are made in napari.

**1. Write a config.** `--species` is the [skeleton](../reference/skeletons.md) with the body points that your pose model finds. For
PoseR's own `zeb.pt` it is `zebrafishlarvae`. `--classes` is the number of behaviours, with "other". Then open the file and set
`fps` to the frame rate of your videos.

```bash
poser init --species zebrafishlarvae --classes 4
```

**2. Find the poses.**

```bash
poser batch videos/*.mp4 --mode pose_estimation --checkpoint my_pose.pt --output poses
```

**3. Label bouts in napari.** [Find bouts](extract-bouts.md), [give them labels](annotate-behaviours.md) and save the training
data in a folder `annotations`.

**4. Train.** `--output runs` saves the decoder in a folder `runs` beside your data.

```bash
poser train annotations/*_pose.npy --name v1 --epochs 200 --output runs
```

**5. Try the decoder** on a recording that it was not trained on. This saves one number per frame, the behaviour, in
`new_recording.predictions.json` ([where that is](predict-behaviours.md#where-the-results-are)).

```bash
poser predict new_recording.h5 --checkpoint runs/v1/checkpoints/last.ckpt
```

[Check a decoder](check-a-decoder.md) shows how to compare the result with your own labels. If it is not good enough, label more
bouts, add the new files to the `annotations` folder and train again under a new name.

**6. Use it on all recordings.**

```bash
poser batch poses/*.h5 --checkpoint runs/v1/checkpoints/last.ckpt --output results
```

## Another species

A decoder works only for the body points it was trained on. For another animal, choose its skeleton and train a new decoder.
This example is for a mouse with 13 body points.

**1. Look at the skeleton.** `poser skeleton list` shows all of them. You can also
[write your own](../reference/skeletons.md#write-your-own).

```bash
poser skeleton info mouse1
```

**2. Write a config.** Save this as `mouse_config.yml`:

```yaml
model:
  layout: mouse1
  num_nodes: 13
  num_class: 3
```

**3. Train** on your labelled mouse recordings:

```bash
poser train mouse_pose.npy --config mouse_config.yml --name mouse_v1
```

`poser train` and the **Train** panel always start from zero. They cannot go on from another decoder yet.

## Good to know

- The decoders are saved in `<run name>/checkpoints/`, in the folder `data/runs` or the one you give with `--output`
  ([where that is](../reference/file-formats.md#where-generated-files-are-saved)). The files `best-….ckpt`, up to three,
  had the lowest `val_loss`: it is the number at the end of the name. `last.ckpt` is a copy of the newest of them.
- Give every training its own name. With a name used before, the new decoder is called `last-v1.ckpt`, and `last.ckpt` stays
  the old one.
- The clips kept for checking come from the same recordings as the training clips. To know how well a decoder works on a new
  recording, score it on one that was not in the training.
- Bouts without a label are left out of the training.
- Behaviours are matched by name, so "swim" may have another number in each recording.
- `*_classification.h5` files (button 1) need a config with the names of the behaviours under `behaviour_schema`.

## Next

[Recognise behaviours in a new recording](predict-behaviours.md) or [check how good the decoder is](check-a-decoder.md)

# Fine-tune a pose model

This guide is for people whose animals are not found well by the pose models of PoseR, or who need other body points. At the
end you have a pose model of your own. You start from a trained model and train it further with frames of your videos, which
is called fine-tuning.

There are two steps: save frames with the right body points, then train.

## 1. Save frames in napari

<img src="../assets/ui/analysis-panel.png" width="480" alt="The Analysis panel, with Export Frame for Finetuning at the bottom"><br>
*The Analysis panel. PoseR 0.0.1b8.dev*

You need the group **Export Frame for Finetuning** at the bottom. [Find bouts](extract-bouts.md) explains the numbers.

With a pose file, you correct the points that PoseR shows:

1. Open the video with its points ([See the video behind the points](load-data.md#see-the-video-behind-the-points)).
   The pose file is active and both layers are visible.
2. Open **Plugins → PoseR → PoseR — Analysis** and choose the animal under **Individual**.
3. Go to a frame with the slider.
4. Click the layer of the points in napari's layer list and choose the tool **Select points** above it. Drag wrong points
   to the right place. If a body point is hidden, click its point and press Delete. It is saved as not visible.
5. Choose **Analysis → Format → YOLO (pose estimation)**.
6. Click **Save Current Frame…** and choose a folder.
7. Go to the next frame and save it into the same folder.

Without a pose file, you set the points yourself:

1. Activate the video in the **Data** panel.
2. Add a new points layer with the button above napari's layer list, and choose the tool that adds points.
3. Go to a frame and click every body point of one animal, **in the same order in every frame**. Skip frames in which a
   body point is hidden.
4. Open **Plugins → PoseR → PoseR — Analysis** and save the frame as in steps 5 and 6 above.
5. Delete your points layer before you go to another video. Otherwise PoseR saves the old points with the new video.

PoseR writes the picture to `images/` and the points to `labels/` in your folder. If no animal was found in a frame of a
pose file, the file with the points is empty. The model then learns this picture as an example without an animal.

> [!IMPORTANT]
> Save frames that show one animal. PoseR saves the points of one animal per frame, the one under **Individual**. The model
> would learn that the others are background.

Save some frames into a second folder too, for example `check_frames/`. The training does not learn from them. It uses them to
measure how good the model is.

## 2. Train

The examples start from `zeb.pt`, the model for zebrafish larvae. Download it from the
[release](https://github.com/pnm4sfix/PoseR/releases/tag/v0.0.1b4) into the folder in which you run the command. Your saved
frames are in `my_frames/` and `check_frames/`.

In the terminal (in the Anaconda Prompt on Windows, write it in one line, without the `\` signs):

```bash
poser finetune my_frames/ \
    --val-dir check_frames/ \
    --weights zeb.pt \
    --keypoints 19 \
    --epochs 50 \
    --batch 16
```

`--keypoints` is the number of body points in your frames. The points that `zeb.pt` finds are 19. An epoch is one pass through all frames. `--batch` is the number
of frames that the model sees together. Lower it if the graphics card runs out of memory.

In Python:

```python
from poser.training.finetune_yolo import finetune_yolo

run_dir = finetune_yolo(
    images_dir="my_frames/",
    val_dir="check_frames/",
    base_weights="zeb.pt",
    num_keypoints=19,       # body points in your frames
    epochs=50,
    freeze_backbone=True,   # False trains all layers of the model
)
print("New model:", run_dir / "weights/best.pt")
```

The new model is `finetune/run/weights/best.pt` in PoseR's data folder
([where files are saved](../reference/file-formats.md#where-generated-files-are-saved)). The next training goes to `run-2`.

## 3. Use the new model

1. Open **Inference → Browse for custom .pt…** and choose `best.pt`.
2. Go on as in [Find poses](find-poses.md).

In the terminal, give the path of `best.pt` to `poser batch` as `--checkpoint`.

## Good to know

- Without `--val-dir`, the training measures the model on the same frames it learned from. The numbers then do not tell you
  how good the model is on new frames.
- `--weights` needs the path of a file. The `yolo11…-pose.pt` models for people are the exception: they are downloaded if
  the file is missing.
- Moving points in napari does not change the pose file. The new places are used only for the frames that you save.
- The training uses the first NVIDIA graphics card. Without one it uses the processor, which is slower.
- By default the first layers of the model stay as they are, and only the later ones learn.
- The other format, **Classification (behaviour)**, saves poses with a label for [training a decoder](train-a-model.md).

## Next

[Find poses](find-poses.md) with your new model

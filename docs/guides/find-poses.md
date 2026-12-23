# Find poses

This guide is for people who have videos and no pose files yet. At the end you have a pose file for each video: the place of
every body point in every frame.

![Choosing a pose model in the Inference panel, running it, and going through the video with its new body points](../assets/demos/find-poses.gif)
*Finding the body points of a zebrafish larva. The waiting, here 14 seconds for 700 frames, is shortened, and the window for the file name is not shown. PoseR 0.0.1b8.dev*

A **pose model** is a network that finds body points. PoseR has models for zebrafish, flies and mice. For another animal you
need [a model of your own](fine-tune-a-pose-model.md).

## In napari

Add a video in the **Data** panel and open it with a double-click ([Load your data](load-data.md)). Close the panel with the cross in
its title: the video stays open, and a laptop screen has room for [only one panel](load-data.md#panels-on-a-small-screen). Then open
**Plugins → PoseR → PoseR — Inference**. The **Mode** is **Pose Estimation**.

1. Choose the model of your animal under **Pretrained model**.
2. Set **Max individuals** to the number of animals in the video. With more than one animal, also set **Inference mode** to
   **track**.
3. Click **▶ Run pose estimation (active video)** and choose a name for the pose file.
4. Wait for "Pose estimation done." in the text field at the bottom. The body points appear on the video.
5. Check them: click the picture and hold the right arrow key.

PoseR proposes the name `<video>_poser_coords.h5`, for example `fish01.mp4_poser_coords.h5`, and links the file to its video.

### Many videos at once

1. Add all videos in the **Data** panel.
2. Choose the model and the options as above, and click **▶▶ Run pose estimation (all session videos)**.
3. Choose a folder. PoseR writes one pose file for each video.
4. Wait for "Pose estimation done." The points of all videos now lie on top of each other.
5. Double-click a video in the **Data** panel, and only its own points are left. If the video covers them,
   [move the points above it](load-data.md#see-the-video-behind-the-points).

## The panel

<img src="../assets/ui/pose-page.png" width="480" alt="The Pose Estimation page with numbers"><br>
*The Inference panel, page Pose Estimation. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Mode** | Changes between finding poses and [recognising behaviours](predict-behaviours.md). |
| 2 | **Pretrained model** | `zeb.pt` for zebrafish larvae, `fly3.pt` for flies, `mouse7.pt` and `mouse13.pt` for mice. |
| 3 | **Browse for custom .pt…** | Adds a pose model of your own to the list and selects it. |
| 4 | **Max individuals** | The most animals that PoseR reports in one frame. |
| 5 | **Inference mode** | **predict** looks at every frame alone. **track** follows each animal from frame to frame. |
| 6 | **Image size** | The size to which a frame is scaled for the model, a multiple of 32. **auto** takes the size the model was trained with. |
| 7 | **▶ Run pose estimation (active video)** | Works on the active video and asks for a file name. |
| 8 | **▶▶ Run pose estimation (all session videos)** | Works on every video in the session and asks for a folder. |
| 9 | The text field | Says what PoseR is doing, and what went wrong. |

**Batch size** is the number of frames that go through the model together in **predict** mode. Lower it if the graphics card
runs out of memory. **Zarr camera axis** chooses the camera of a zarr recording with several cameras, counted from 0.
The **?** beside each option explains it.

## In the terminal

Go to the folder of your videos with the command `cd`, for example `cd Videos`, and run this. In the Anaconda Prompt on
Windows, write it in one line, without the `\` signs.

```bash
poser batch video1.mp4 video2.mp4 \
    --mode pose_estimation \
    --checkpoint zeb.pt \
    --individuals 1 \
    --output pose_output/
```

This writes `video1.mp4_poser_coords.h5` and `video2.mp4_poser_coords.h5` to `pose_output/`. The table `batch_manifest.csv`
beside them says for every video if it worked. The terminal always uses the **track** mode.

## In Python

```python
from poser import BatchJob

job = BatchJob(
    video_files=["video1.mp4", "video2.mp4"],
    mode="pose_estimation",
    checkpoint="zeb.pt",
    n_individuals=1,
    output_dir="pose_output/",
)
for result in job.run():
    print(result.video_path, result.status, result.output_path)
```

## Good to know

- PoseR downloads a model when you first use it, so you need the internet once
  ([sizes](install.md#test-data-and-trained-models)).
- Every model finds its own list of body points. For `zeb.pt` these are the 19 points of the
  [skeleton](../reference/skeletons.md) `zebrafishlarvae`. You need this name when you train a decoder.
- The `yolo11…-pose.pt` models in the list find 17 body points of people. They are not made for animals.
- In **predict** mode with several animals, `ind1` can be another animal in the next frame. In **track** mode, an animal
  that was lost for a while can come back under a new name, so a file can hold more names than there were animals.
  To put names on animals that look a little different, see [Name every animal](name-animals.md).
- If you run a video again and choose the same file name or folder, the new pose file replaces the old one. With a folder,
  PoseR does not ask first.
- In napari, a video in which no animal was found gets no pose file.
- To see poses from the terminal or Python with their video, follow
  [See the video behind the points](load-data.md#see-the-video-behind-the-points).

## Next

[Find bouts](extract-bouts.md)

# Quick start: from a recording to its behaviours

This tutorial is for people who open PoseR for the first time. You take a small recording of a zebrafish larva, let PoseR
find out when it swam and in which direction, and check the answer against labels that a person made.

You need PoseR ([install it](../guides/install.md)), but you do not have to know how to program. PoseR is an addition to
**napari**, a program that shows videos and images. Most of the time goes into two downloads and one calculation of a few minutes.

## 1. Get the recording and a decoder

Download two files and unpack both into one folder:

- [TestData.zip](https://github.com/pnm4sfix/PoseR/releases/download/v0.0.1b4/TestData.zip) (52 MB) holds the video,
  the places of 19 **body points** in every frame, such as the eyes and the tip of the tail, and **labels**: the names that a
  person gave to the movements. A **frame** is one picture of the video.
- [BehaviourModels.zip](https://github.com/pnm4sfix/PoseR/releases/download/v0.0.1b4/BehaviourModels.zip) (76 MB) holds
  trained **decoders**. A decoder is a program that has learned from examples to recognise behaviours.

You use these files:

| File | What it is |
|-|-|
| `PoseRTestData/test_video.avi` | the video, 330 frames per second |
| `PoseRTestData/test_DLC_file.h5` | the **pose file**: the places of the body points, found with the program DeepLabCut |
| `PoseRTestData/test_classification_file.h5` | the labels made by a person |
| `PoseRTestData/decoder_config.yml` | the names of the behaviours |
| `BehaviourModels/preprint/zeblr.ckpt` | a decoder for larvae that swim forward, left or right |

## 2. Open the recording

Open a terminal, on Windows the Anaconda Prompt, and start napari:

```bash
conda activate PoseR
napari
```

Make the window as large as your screen. You work with PoseR in panels at its side. Open the first one with **Plugins → PoseR → PoseR — Data**. On a
Mac, the menu **Plugins** is at the top of the screen.

![Opening the Data panel from the menu, adding the video and the pose file, showing both, and going to frame 570](../assets/demos/load-data.gif)
*Opening the video and its body points. The windows in which you choose a file are not shown. PoseR 0.0.1b8.dev*

1. Click **Add Video(s)…** and choose `test_video.avi`.
2. Click **Add Pose File(s)…** and choose `test_DLC_file.h5`.
3. Double-click `test_video` in the list. The video opens in the middle of the recording.
4. Double-click `test_DLC_file`. The body points open, and the video disappears.
5. On the left, napari lists the points and the video as two **layers**, like sheets that lie on top of each other. Click the
   eye of `test_video_video`, and you see both.
6. Go to frame 570: beside the slider under the picture are two numbers. Double-click the left one, so that it is marked, type
   `570` and press Enter.
7. Hold the right arrow key. Soon after frame 600 the fish turns to the right. Most of the time it rests.

The mouse wheel makes the picture larger or smaller. The house below the list of layers shows the whole picture again.

## 3. Find the moments in which it swims

A stretch in which something happens is a **bout**. PoseR finds bouts from the movement of the body points.

Close the **Data** panel with the cross in its title to make room. Your recordings stay open. Then open
**Plugins → PoseR → PoseR — Analysis**.

![Finding bouts in the Analysis panel, and watching one of them](../assets/demos/extract-bouts.gif)
*Finding the bouts and watching one. PoseR 0.0.1b8.dev*

1. Set **FPS** to `330`, the frames per second of this video.
2. Set **Center node index** to `13`. This body point is near the middle of the larva, because most of its length is tail.
3. Click **▶ Detect Bouts Automatically**. The panel says `Bouts detected: 83`.
4. Hide this panel with the second button in its title. Open **Plugins → PoseR → PoseR — Annotation** and click the second bout
   in the list. The video goes to its first frame, 577.
5. Click the play button at the left end of the slider: the fish turns. Click it again to stop.

napari plays 10 frames per second, which is slow for this video. Click the play button with the right mouse button, type `50`
beside **frames per second** and press Enter, as in the film.

Now click the first bout. In this one the fish rests, and only the body points tremble. With a **Threshold** of 5 in the
**Analysis** panel, this bout is gone.

> [!TIP]
> [How PoseR finds bouts](../explanation/bout-detection.md) explains with pictures what happened here.

## 4. Let a decoder say what the fish does

PoseR shows the answer of the decoder as an **ethogram**: a strip that says which behaviour happens when.

Close the panels that are open. Open **PoseR — Ethogram**, and hide it with the second button in its title. A hidden panel still
receives the result, but only if you opened it before you predict. Then open **PoseR — Inference** and choose
**Behaviour Decoding** under **Mode**.

![Predicting the behaviours and looking at them in the Ethogram](../assets/demos/predict-behaviours.gif)
*Predicting the behaviours. The waiting is shortened. PoseR 0.0.1b8.dev*

1. Click **Browse for checkpoint (.ckpt)…** and choose `zeblr.ckpt`.
2. Click **▶ Predict behaviours (active file)**. In the window that opens, go to the folder into which you unpacked the two files,
   and press **Save**, so that you find the file again in part 5. Do not take `PoseRTestData` itself: on a Mac, nothing can be saved
   there. Then wait until the text field says `done`.
3. Close the **Inference** panel, and choose **PoseR — Ethogram** in the menu again. Move the slider to go through the recording.

In the film, the **Ethogram** lies below the picture. If you want that too, drag it by its title to the lower edge of the window.

The decoder looks at all 38,065 frames. This took two to four minutes on a laptop with a graphics processor that PoseR can use: an
NVIDIA card, or the one in a Mac with an Apple chip. Without one it takes much longer.

The **Ethogram** has two rows. The lower one, **Predictions**, is the answer of the decoder: red is `cls0`, swimming forward,
and blue is `cls2`, a turn to the right. The line below the rows names the behaviour in the present frame, after `Pred`. This
decoder is old and holds only numbers. Decoders that you train yourself also hold the names.

The upper row, **Annotations**, is for your own labels. You gave none, so ignore it and its colours. In the film, the bouts
had been labelled before.

The decoder gives every frame a behaviour, also when the fish rests. Only the answers inside the bouts count, and part 5
compares only those.

## 5. Check the answer

A person has labelled the same recording. The **Metrics** panel compares the two. Close the other panels and open
**PoseR — Metrics**.

![Choosing three files in the Metrics panel, then reading the score of the test recording](../assets/demos/check-a-decoder.gif)
*Comparing the decoder with the person. The windows for choosing files are not shown. PoseR 0.0.1b8.dev*

1. Click **Browse…** beside **Predictions** and choose `test_DLC_file_predictions.npy`, which you saved in part 4.
2. Click **Browse…** beside **Hand labels**, set the file type to **Classification files**, and choose
   `test_classification_file.h5`.
3. Click **Browse…** beside **Class names**, set the file type to **Decoder config**, and choose `decoder_config.yml`. It holds
   the names of the behaviours.

The person marked 62 bouts, fewer than the 83 that PoseR found in part 3. The panel compares 61 of them, because the person left
one `unclassified`. It shows an accuracy of 0.951: the decoder gave 58 of 61 bouts the same name as the person.

The square in the middle counts these bouts. A row is the label of the person, a column the answer of the decoder. The `3` in the
lower left corner counts the mistakes: turns to the right that the decoder took for swimming forward.
[Check a decoder](../guides/check-a-decoder.md) explains the rest of the panel.

## You did it

You went the whole way from a recording to its behaviours. Now try your own:

- [Load your data](../guides/load-data.md), or [find the poses](../guides/find-poses.md) if you only have videos.
- [Label behaviours](../guides/annotate-behaviours.md) and [train a decoder](../guides/train-a-model.md) that knows the
  behaviours that you care about.
- With several animals in one video, [give every animal a name](../guides/name-animals.md).

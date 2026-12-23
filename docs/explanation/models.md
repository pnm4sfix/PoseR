# How PoseR recognises a behaviour

This page is for everyone who [trains](../guides/train-a-model.md) or [uses](../guides/predict-behaviours.md) a decoder and wants
to know what it looks at. You need no mathematics.

![A decoder labels every frame of a recording. Then a fish turns and swims on, and the Ethogram shows the labels of a person and of the decoder](../assets/demos/how-a-behaviour-is-recognised.gif)
*A published decoder and the test recording of a zebrafish larva. The prediction took more than two minutes and is shortened. The fish is slowed down. PoseR 0.0.1b8.dev*

A decoder never sees the video. It sees the body points: where each one is in every frame, and how sure the
[pose model](../guides/find-poses.md) was about it. In the film:

1. The video is hidden. The decoder gets only what is left: the body points.
2. The decoder is loaded. It knows three behaviours: `forward`, `left` and `right`.
3. It gives every frame of the recording one of these three labels.
4. The video is back. The **Ethogram** shows the whole recording as two rows: the labels of a person above, those of the
   decoder below.
5. The fish turns to the right, and both say so. The last line of the **Ethogram** belongs to the frame that you see: `Ann` is
   short for annotation, the label that the person gave, and `Pred` for prediction, the label of the decoder.
6. The fish rests. In the upper row, everything outside a [bout](bout-detection.md) is `other`. The decoder does not know this
   word, so it still has to choose one of its three labels.
7. The fish swims on. Both say `forward`.

The two rows have their own colours: red is `other` above and `forward` below. So compare the names, not the colours. Grey is a
bout without a label: the person labelled 61 of the 83 bouts that PoseR finds in this recording.

<details>
<summary>How the film was made</summary>

It shows the files of the [quick start](../tutorials/quickstart.md). Two things were done before:

- The bouts got their labels in the **Annotation** panel, the same ones as in the published file `test_classification_file.h5`.
  The **Ethogram** cannot open that file.
- The published decoder `zeblr.ckpt` holds only numbers for its behaviours.
  [`poser model repair`](../reference/cli.md#poser-model-repair) has added the names from `decoder_config.yml`. They also list
  `unclassified`, which the decoder never answers.

</details>

## A clip around every frame

One frame does not show a behaviour. A bent tail can belong to a turn or to a swim forward. So the decoder gets a **clip**: the
body points in the frames before and after. The decoder in the film takes 300 frames, `T2 300` in the panel. That is less than a
second in this fast recording.

![The fish with its body points in five frames, before, during and after a turn](../assets/ui/clip-of-a-turn.png)
*Five of the 300 frames from which the decoder finds the label of frame 6,408, `right`. It gets only the white points, not the picture behind them. PoseR 0.0.1b8.dev*

Every clip is prepared in the same way:

- The body point in the middle of the animal, `centre node` in the panel, is moved to the centre in every frame. So it does not
  matter where the animal is. The decoder does not see how far it swims either.
- The whole clip is turned so that the head points up in its first frame. So it does not matter which way the animal looked at
  the start, and a turn after that stays visible.

What is left is how the body bends and turns. A test with the same recording shows it: when all points are moved or turned
together, the labels of the bouts stay the same. In a mirrored copy, 51 of the 56 turns to the right become
turns to the left.

A label begins before the movement and ends after it, because the clips around these frames hold the movement too. In the film,
the fish turns for about 80 frames, but the decoder says `right` for 246. That is why it still says `right` in step 6, when the
fish already rests.

<!-- figure: behaviours -->

## A network that knows the body

This command shows what the network of a decoder takes in and gives out:

```bash
poser model inspect zeblr.ckpt
```

```text
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Property         ┃ Value                                                     ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ num_nodes        │ 19                                                        │
│ in_channels      │ 3                                                         │
│ num_class        │ 3                                                         │
│ layout           │ zebrafishlarvae                                           │
…
```

It takes in 19 body points, and 3 numbers for each: x, y and the confidence, which says how sure the pose model was. It gives
out 3 behaviours. `layout` is the [skeleton](../reference/skeletons.md), the list that says which body points are connected.

The network looks at a clip in three rounds. Each round has two steps:

1. It looks at every body point together with the points that are connected to it.
2. It looks at the same point in the four frames before and the four frames after.

Each round goes on with what the round before has found. So after three rounds, every result covers 25 frames and points up to
three connections away: no longer a single point, but the movement of a part of the body. At the end, the network takes the
average over the whole clip.

This kind of network is called a spatial temporal graph convolutional network, ST-GCN
([Yan, Xiong and Lin 2018](https://arxiv.org/abs/1801.07455)).

The connections come from the skeleton that you name in the config
([the settings that matter most](../guides/train-a-model.md#the-settings-that-matter-most)). Without one, PoseR connects every
body point with every other one and does not turn the clips.

For six built-in skeletons, this version connects other points than their list says. The skeleton of the decoder in the film is
one of them. A decoder learns with these connections, so it works with them. The page about
[skeletons](../reference/skeletons.md#built-in-skeletons) names all six.

## The answer

The network gives every behaviour a score. The behaviour with the highest score becomes the label of the frame. The panels show
only this label. They do not say how close the decision was.

For a whole bout, the panels take the label that comes most often in its frames. Counted like this, the decoder in the film
agrees with the person on all 5 swims forward and on 53 of 56 turns to the right. The person found no turn to the left. The
[command for many recordings](../guides/batch-processing.md) takes the label in the middle of the bout.

## How it learns

Before the training the network knows nothing and guesses. Then it sees clips from the bouts that you labelled, and clips from
the frames between them as "other", again and again. After every step it is corrected a little, so that its answers fit your
labels better.

- PoseR keeps one clip in five aside and tests the network on them. The decoders that do best there are saved. These clips often
  come from the same bouts as the others, so this test is easy. To know how good a decoder is,
  [check it](../guides/check-a-decoder.md) on a recording that was not in the training.
- Clips are changed at random: turned by up to 30 degrees, made smaller or up to three times larger, and every body point is
  moved by up to 2 pixels. This makes it harder to learn single clips by heart.
- Rare behaviours are shown as often as common ones.

## What this means for you

- **The same body points.** A decoder works only with the body points that it learned from, in the same order. PoseR checks how
  many there are, but not their order.
- **The same frame rate.** 300 frames are 0.9 seconds at 330 frames per second, but 12 seconds at 25. With only every second frame
  of the test recording, this decoder takes 4 of the 5 swims forward for turns. With every 13th frame, about 25 per second, it
  takes all 5 for turns, and 10 of the 56 turns to the right for turns to the left.
- **It always answers.** Every frame gets a label, also when the animal rests. The decoder in the film has no label for rest, so
  trust its labels only inside bouts. A decoder that you train with files from the **Annotation** panel also learns "other" from
  all frames outside your bouts, so mark every bout of your behaviours.
- **It knows only what you showed it.** A behaviour without examples is always called something else.

The code is in `src/poser/models/` and `src/poser/core/inference.py`.

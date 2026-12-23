# PoseR

PoseR finds out what animals do in videos. It is an addition (a plugin) to [napari](https://napari.org), a free program that shows
videos and images. These pages are for everyone who films animals and wants to know what they do, when they do it, and which
animal did it.

**New here?** [Install PoseR](guides/install.md), then follow the [quick start](tutorials/quickstart.md) with a small
recording that is ready for you.

![A tour of PoseR in napari: body points on a zebrafish larva, a bout that gets a label, the behaviours of a whole recording, and eight calves with their names](assets/demos/overview.gif)
*A zebrafish larva with its body points, a bout that gets a label, the labels of a person and of a decoder, and eight calves with their names. PoseR 0.0.1b8.dev*

Video of the calves: [8-Calves](https://huggingface.co/datasets/tonyFang04/8-calves), Fang, Hannuna and Campbell,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The outlines were made with SAM 2.

## The way through PoseR

Each step is done in one of PoseR's panels, and has a guide.

<!-- figure: way -->

<table>
<tr>
<td width="45%"><img src="assets/ui/step-1-load.png" width="360" alt="A fish with its body points in the viewer, and the list of recordings beside it"></td>
<td>

**1. Load a recording** in the **Data** panel

The video is open in napari, with its body points if you have them.

[Load your data](guides/load-data.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-2-poses.png" width="360" alt="A zebrafish larva with white points from the head to the tip of the tail"></td>
<td>

**2. Find poses** in the **Inference** panel

You have a pose file: the places of all body points in every frame.

[Find poses](guides/find-poses.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-3-bouts.png" width="360" alt="The settings, the button Detect Bouts Automatically, and below it the number of bouts"></td>
<td>

**3. Find bouts** in the **Analysis** panel

You have a list of bouts: the stretches in which the animal moved.

[Find bouts](guides/extract-bouts.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-4-label.png" width="360" alt="The list of bouts, some of them with the label right or forward"></td>
<td>

**4. Label them** in the **Annotation** panel

Your bouts have labels: the names of the behaviours that you saw.

[Label behaviours](guides/annotate-behaviours.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-5-train.png" width="360" alt="The green button Start Training and the log of a training"></td>
<td>

**5. Train a decoder** in the **Train** panel

You have a decoder: a network that recognises your behaviours.

[Train a decoder](guides/train-a-model.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-6-ethogram.png" width="360" alt="Two coloured strips: the labels of a person above, mostly grey, and those of the decoder below, in every frame"></td>
<td>

**6. Let it find behaviours** in the **Inference** panel

Every frame of a recording has a behaviour, and the **Ethogram** panel shows them all. The upper row shows the labels of a
person, grey where there is none. The lower row shows those of the decoder. This decoder has no label for rest, so its labels
count only inside the bouts.

[Predict behaviours](guides/predict-behaviours.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-7-check.png" width="360" alt="A table with the labels of a person in its rows and those of the decoder in its columns"></td>
<td>

**7. Check it** in the **Metrics** panel

You know how often the decoder agrees with a person, and what it mixes up. Here it agrees in 58 of 61 bouts. It took the other
3, turns to the right, for swimming forward.

[Check a decoder](guides/check-a-decoder.md)

</td>
</tr>
<tr>
<td width="45%"><img src="assets/ui/step-8-identity.png" width="360" alt="Eight calves with coloured outlines and their names"></td>
<td>

**8. Name the animals of a group** in the **Identity** panel

Every animal with an outline has its name, in the whole video. PoseR found the names that have a number. The calves are
named after their coats: Belt has a black belt, Spots has many black spots, and Rear is black with a white rear end.

[Name every animal](guides/name-animals.md)

</td>
</tr>
</table>

*What the window shows in every step. PoseR 0.0.1b8.dev*

Steps 1 to 5 teach PoseR your behaviours, and steps 6 and 7 use what it has learned. Step 8 is for videos of several animals. It
needs only step 1, and the outline of every animal from another program.

You do not have to do every step:

- With pose files from DeepLabCut or SLEAP, leave out step 2.
- With a trained decoder, leave out steps 3 to 5. If it has no label for rest, like the one in the pictures, find the bouts
  (step 3) too, because its labels count only inside them.
- To check a decoder in step 7, you need the bouts and labels of steps 3 and 4 for at least one recording.

In the film and in step 6, the labels of the person come from the published file of this recording. The **Ethogram** cannot open
this file, so it was converted, with grey for every frame without a label. Your own labels from the **Annotation** panel look
different: there, the frames outside your bouts are called `other` and are red.

## What do you want to do?

| I want to … | Page | Where |
|-|-|-|
| work on many recordings at once | [Process many recordings](guides/batch-processing.md) | **Inference** panel, or the terminal |
| go from raw videos to my own decoder with commands | [From raw videos to your own decoder](guides/train-a-model.md#from-raw-videos-to-your-own-decoder) | the terminal, and napari for the labels |
| mark a bout that PoseR missed | [Mark bouts by hand](guides/extract-bouts.md#mark-bouts-by-hand) | **Analysis** panel |
| let a decoder label the bouts, and correct it | [Let a decoder label first](guides/annotate-behaviours.md#let-a-decoder-label-first) | **Annotation** panel |
| work with another species | [Another species](guides/train-a-model.md#another-species) | the terminal |
| teach a pose model my animal | [Fine-tune a pose model](guides/fine-tune-a-pose-model.md) | **Analysis** panel, then the terminal |
| score the published decoders | [Reproduce the paper](guides/reproduce-the-paper.md) | Python |
| use my own network | [Add a model](guides/add-a-model.md) | Python |

## How does it work?

These pages explain in plain words what happens inside. You need no mathematics.

- [How PoseR finds bouts](explanation/bout-detection.md)
- [How PoseR recognises a behaviour](explanation/models.md)
- [How PoseR tells animals apart](explanation/identity.md)
- [How well PoseR works](explanation/results.md): how often its answers are correct
- [How the code is built](explanation/architecture.md), for people who want to change it

## Look something up

- [Commands](reference/cli.md) for the terminal
- [Configuration](reference/configuration.md): every setting of a training
- [Files](reference/file-formats.md): what PoseR reads, what it writes and where
- [Python](reference/python-api.md): PoseR in your own scripts
- [Skeletons](reference/skeletons.md): the body points of each species

## Words on these pages

| Word | Meaning |
|-|-|
| **napari** | The program in which PoseR works. It shows videos and images. |
| **Layer** | The video, the body points and the outlines are layers in napari, like sheets that lie on top of each other. |
| **Body point** | A part of the animal that is followed, such as an eye or the tip of the tail. Other programs say *keypoint* or *node*. |
| **Pose file** | The places of all body points in every frame of a recording. |
| **Bout** | A stretch of the recording in which the animal does something, from a first to a last frame. |
| **Label** | The name of the behaviour in a bout or in a frame, given by a person or by a decoder. |
| **Decoder** | A trained network that recognises behaviours from body points. Its file, the *checkpoint*, ends in `.ckpt`. |
| **Clip** | A short stretch of a recording, which a decoder looks at as a whole. |
| **Ethogram** | A strip that shows which behaviour happens when. |
| **Pose model** | A trained network that finds body points in a video. A `.pt` file. |
| **Skeleton** | The list of body points of a species, and which of them are connected. |
| **Session** | The recordings that you work on, with their bouts and labels. |
| **Mask** | The outline of an animal in one frame, as a picture. |
| **Piece** | A stretch in which PoseR followed one animal of a group without doubt. |

## What works today

<details>
<summary>Every function, panel by panel</summary>

**Data**

- Pose files from DeepLabCut (`.h5`, `.csv`), SLEAP and PoseR, one by one or a whole folder
- Videos, TIFF stacks and zarr recordings, also with several cameras
- A list of recordings with their state, saved in a session file

**Inference**

- Finding poses with models for zebrafish, flies and mice, or with your own YOLO pose model
- Finding poses in one video or in all videos of the session
- Recognising behaviours in one recording or in all recordings of the session
- Predictions as `.npy`, `.csv` and `.json`

**Analysis**

- Finding bouts with two methods, for each animal
- Marking bouts by hand
- Saving single frames to train a pose model or a decoder

**Annotation**

- Your own list of behaviours, labelled with buttons or digit keys
- Labels from a decoder, to correct them
- Training files, one set per animal

**Ethogram**

- Your labels and the predictions along the recording

**Identity**

- Names for every animal in a group video, from its outlines (masks) and a few examples

**Train**

- Training in the background, with the log in the panel
- Every setting in one configuration file

**Metrics**

- Accuracy, confusion matrix, precision and recall against labels made by hand

</details>

What is planned is on the [roadmap](roadmap.md). Something does not work?
[Tell us](https://github.com/pnm4sfix/PoseR/issues), and attach the [log file](reference/file-formats.md#the-log).

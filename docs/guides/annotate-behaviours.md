# Label behaviours

This guide is for people who have found bouts and want to say which behaviour each one shows. At the end you have files from
which a **decoder** can learn: a network that recognises behaviours.

![Adding two behaviours, watching two bouts, giving them a label and saving the training data](../assets/demos/annotate-behaviours.gif)
*Adding two behaviours, labelling bouts and saving them for a training. The window in which you choose a file is not shown. PoseR 0.0.1b8.dev*

## In napari

Activate a recording and [find its bouts](extract-bouts.md). Close or hide the other panels to make room: the recording and its bouts
stay. Then open **Plugins → PoseR → PoseR — Annotation**. The bouts are
in the list. You do not need the button above it, **Load Bouts from Analysis Panel**.

1. Under **Manage Labels**, type the name of a behaviour and click **Add**. Do this for each behaviour.
2. Remove `[1] behaviour_1` and `[2] behaviour_2`, which are only examples. The first one is already chosen, so click **Remove**
   twice.
3. Click a bout in the list. The video goes to its first frame. Click the play button **▶** at the left end of the slider to
   watch the bout, and once more to stop. One bout is already chosen: to go to that one, click another bout first.
4. Click the button of the behaviour that you saw. PoseR goes to the next bout. Your first behaviour has the number 3, because
   the two examples had 1 and 2.
5. Click **Save Training Data (.npy)…** and choose a name, in a folder that you will find again. If some bouts have no label,
   PoseR asks whether to go on. A training leaves these bouts out.

In the **Data** panel, select the file and click **Mark Done**. Then click **Next Pending ▶** for the next file.

Click **Save Session** in the **Data** panel at any time. It keeps the bouts, their labels and the names of the behaviours.
**Load Session** brings them back another day.

### Which label?

- **One of your behaviours**, if you saw it in the bout.
- **`[0] other`**, if you saw none of them. It means "nothing that I am looking for". Every frame outside the bouts is
  `other`, too. A decoder learns `other` like a behaviour, so that it can also say that nothing of interest happens.
- **No label**, if you are not sure. Go on with **Next ▶**.

The film shows the recording of the [quick start](../tutorials/quickstart.md). 61 of its 83 bouts have the label that a person
gave them: 56 `right` and 5 `forward`. In bout 1 the fish rests and only its body points tremble, so it is `other`. For the
other 21 the person named no behaviour, so they have no label here either.

## The panel

<img src="../assets/ui/annotation-panel.png" width="480" alt="The Annotation panel with numbers"><br>
*The Annotation panel. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Detected Bouts** | All bouts of the recording, with their frames and labels. The arrow keys work here too |
| 2 | **◀ Prev**, **Next ▶** | Go to the bout before or after |
| 3 | **Assign Label** | One button for each behaviour, and `[0] other` for a bout that shows none of them |
| 4 | **Label bouts from predictions** | Takes the labels from a decoder (see below) |
| 5 | **Add** | Adds a behaviour with the name you typed |
| 6 | **Remove** | Removes the chosen behaviour. Its bouts lose their label |
| 7 | Statistics | How many bouts have a label, and how many of each behaviour |
| 8 | **Save Training Data (.npy)…** | Saves the files for training |

## What is saved

Each recording gives three files. They go to `training` in
[PoseR's data folder](../reference/file-formats.md#where-generated-files-are-saved), unless you choose another folder:

| File | What is in it |
|-|-|
| `<name>_pose.npy` | The body points of the whole recording |
| `<name>_labels.npy` | One number per frame: the label. 0 is a frame outside every bout or in a bout labelled `other`, -1 a frame in a bout without a label |
| `<name>_schema.json` | The names of the behaviours |

Keep the three files together. Training does not use the frames with -1. If you labelled bouts of several animals, each
animal gets its own files, `<name>_<animal>_pose.npy` and so on. An animal without a labelled bout is left out.
[Files that PoseR reads and writes](../reference/file-formats.md) describes them in detail.

## Let a decoder label first

If you already have a decoder, even a weak one, let it label the bouts. You then correct only its mistakes.

### In napari

1. Activate the new recording in the **Data** panel and [find its bouts](extract-bouts.md). Then close these panels.
2. Open the **Annotation** panel, and hide it with the second button in its title. A hidden panel still receives the predictions,
   but only if you opened it before you predict.
3. Open **Plugins → PoseR → PoseR — Inference** and choose **Behaviour Decoding**.
4. Click **Browse for checkpoint (.ckpt)…** and choose the decoder.
5. Click **▶ Predict behaviours (active file)** and choose where to save the predictions. When it is done, close this panel.
6. Choose the **Annotation** panel in the menu again, and click **Label bouts from predictions**. Each bout gets the behaviour that
   the decoder saw in most of its frames. The list marks these labels, for example `[swim, decoder]`.
7. Go through the bouts and correct the wrong ones with a button or a number key.
8. Click **Save Training Data (.npy)…** and use the files in your next training.

Labels that you gave stay as they are. Labelling from predictions again replaces only the labels of the decoder. Behaviours are
matched by name, and names that are new are added to your labels. In a file with several animals, only the bouts of the first
animal are labelled.

### In Python

```python
from pathlib import Path
from poser import PoseR, SessionManager

# The settings of your training. fps and center_node are used to find the bouts
p = PoseR(config="decoder_config.yml")

# 1. Load the new recording and find its bouts
coords = p.load("new_fish.h5")
bouts = p.detect_bouts(coords)

# 2. Let the weak decoder label every frame: {frame: label, ...}
predictions = p.predict(
    coords_data=coords,
    checkpoint="weak_model_v1.ckpt",
)

# 3. Give each bout the label in its middle
for b in bouts:
    b["label"] = predictions.get((b["start"] + b["end"]) // 2, -1)
    b["label_source"] = "decoder"

# 4. Save a session with the labelled bouts
session = SessionManager()
session.behaviour_labels = {0: "other", 1: "swim", 2: "freeze"}   # the behaviours of the weak decoder
entry = session.add(Path("new_fish.h5").resolve(), Path("new_fish.mp4").resolve())
entry.bouts = bouts
session.save("new_fish_session.json")
```

Then open the session in napari: click **Load Session** in the **Data** panel and double-click the recording. The
**Annotation** panel shows the bouts with their labels, ready to correct.

## Good to know

- You can also press the number of a behaviour instead of its button. This works after a click in the panel. After a click on
  the play button or in the video, napari takes the keys: click the same bout once more, then press the number. Behaviours
  from 10 on have only a button.
- napari plays 10 frames per second. Click the play button with the right mouse button, type another number beside
  **frames per second** and press Enter. In the film it is 50.
- A new behaviour gets the highest number in use plus one. Removing a behaviour does not change the numbers of the others.
- Use the same names in all recordings. Training matches behaviours by name.
- The **Ethogram** panel draws your labels along the recording, in the row **Annotations**.
- **Next Pending ▶** goes past files that are done and comes back to those you skipped.

## Next

[Train a decoder](train-a-model.md)

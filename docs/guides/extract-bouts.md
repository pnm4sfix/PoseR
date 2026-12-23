# Find bouts

This guide is for people with a pose file who want to know when an animal moved. At the end you have a list of **bouts**:
stretches of the recording in which something happens. PoseR can find them for you, or you mark them by hand.

![Finding the bouts of a zebrafish larva in the Analysis panel, then playing one of them](../assets/demos/extract-bouts.gif)
*Finding the bouts of a zebrafish larva and watching one. PoseR 0.0.1b8.dev*

## In napari

### Let PoseR find the bouts

Activate a pose file in the **Data** panel ([Load your data](load-data.md)). Close the panel with the cross in its title: the
recording stays open, and a laptop screen has room for [only one panel](load-data.md#panels-on-a-small-screen). Then open
**Plugins → PoseR → PoseR — Analysis**.

1. Set **FPS** to the number of frames per second of your recording.
2. Set **Center node index** to a body point in the middle of the animal.
3. Click **▶ Detect Bouts Automatically**. The panel shows how many bouts it found.
4. Hide this panel with the second button in its title. Open **Plugins → PoseR → PoseR — Annotation**, which lists the bouts,
   and click one. The video goes to its first frame and stands still. One bout is already chosen: to go to that one, click
   another bout first.
5. Click the play button **▶** at the left end of the slider to watch the bout. Click it again to stop.

Look at some bouts. If they do not fit the movements, choose **PoseR — Analysis** in the menu again. A hidden panel comes back
with your settings. Change the **Threshold** and detect again.

> [!TIP]
> napari plays 10 frames per second. For a fast camera this is slow. Click the play button with the right mouse button, type another
> number beside **frames per second** and press Enter. In the film it is 50, for a camera that took 330.

### Mark bouts by hand

Do this for behaviours that the detection misses, for example those with little movement.

1. In the **Analysis** panel, choose the animal in **Individual**.
2. Move the slider below the video to the first frame of the behaviour and click **Set Start**.
3. Move the slider to the frame after the last frame of the behaviour. The end itself does not belong to the bout.
4. Click **Set End → Add Bout**. The bout joins the others in the **Annotation** panel.

Read the frame number from **Current frame** in the panel. It shows 0 until you move the slider for the first time. Without a
video, the number under the viewer can be lower.

## The panel

<img src="../assets/ui/analysis-panel.png" width="480" alt="The Analysis panel with numbers"><br>
*The Analysis panel. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Method** | How movement is measured: `orthogonal` or `egocentric` |
| 2 | **FPS** | Frames per second of the recording |
| 3 | **Individual** | The animal whose bouts you want |
| 4 | **Center node index** | The body point from which the others are measured, counted from 0 |
| 5 | **Threshold** | How far a movement must stand out. Higher finds fewer, stronger bouts |
| 6 | **Min frames**, **Max frames** | Shorter and longer bouts are left out |
| 7 | **▶ Detect Bouts Automatically** | Finds the bouts of the chosen animal |
| 8 | **Set Start**, **Set End → Add Bout** | Mark a bout by hand |
| 9 | **Save Current Frame…** | Saves one frame as an example for a network ([Fine-tune a pose model](fine-tune-a-pose-model.md)) |

### Choose the settings

- **Method.** Start with `orthogonal`. It looks for changes of direction. `egocentric` looks for any movement of the body
  points around the centre, and adds 20 frames before and after each bout.
  [How PoseR finds bouts](../explanation/bout-detection.md) explains both.
- **FPS.** The panel starts at 25 and does not read the number from your files. The highest number is 500. If it is far
  too low, movements are cut into pieces, and points that only tremble become bouts.
- **Center node index.** Take a point in the middle of the body that is found in nearly every frame. A missing point counts
  as position 0, so a missing centre looks like a large movement. The first body point of the pose file is 0, the second
  is 1. If your file has the points of a [built-in skeleton](../reference/skeletons.md), `poser skeleton list` shows its centre.
- **Threshold.** It starts at 2 for `orthogonal` and at 7 for `egocentric`. If bouts without movement are in the list, raise
  it. If movements are missing, lower it. Choosing another method sets the threshold back to its start.
- **Min frames** and **Max frames.** They start at 10 and 300. For a fast camera, 300 frames can be less than a second.

## In Python

### Save the bouts as a table

```python
from poser import PoseR
from poser.core.io import read_coords, save_coords_to_h5
import pandas as pd

# Load. In DeepLabCut files, clean=True replaces points with a confidence
# below 0.6 by a line between the good points before and after them
coords = read_coords("fish01_DLC.h5", clean=True, confidence_threshold=0.6)

# Find the bouts of the first animal; individual="name" takes another
bouts = PoseR().detect_bouts(
    coords,
    center_node=5,   # a body point in the middle of the animal
    fps=25,
)

print(f"Detected {len(bouts)} bouts")

# Save the table of bouts
df = pd.DataFrame([
    {"start": b["start"], "end": b["end"], "duration_frames": b["end"] - b["start"]}
    for b in bouts
])
df.to_csv("bouts_fish01.csv", index=False)

# Save the positions of the body points: fish01.mp4_poser_coords.h5
save_coords_to_h5(coords, video_file="fish01.mp4")
```

`detect_bouts` uses the start value of the threshold and keeps short and long bouts too, so it can find more than the
panel does.

### Mark and label bouts yourself

```python
import tables
from poser.core.bout_detection import manual_bout
from poser.core.io import read_coords, save_to_h5

coords = read_coords("recording.h5")
animal = next(iter(coords))   # the name of the first animal

# start and end are frame numbers, end is one past the last frame
bouts = [
    manual_bout(start=120,  end=250,  coords_data=coords, individual_key=animal),
    manual_bout(start=480,  end=610,  coords_data=coords, individual_key=animal),
    manual_bout(start=1050, end=1180, coords_data=coords, individual_key=animal),
]

# To train on these labels, list the same names in behaviour_schema of the config
for bout, name in zip(bouts, ["swim", "freeze", "swim"]):
    bout["classification"] = name

# Save as recording.mp4_classification.h5
class LabelTable(tables.IsDescription):
    number = tables.Int32Col()
    classification = tables.StringCol(32)   # names of up to 32 letters
    n_nodes = tables.Int32Col()
    start = tables.Int32Col()
    stop = tables.Int32Col()

save_to_h5(
    classification_data={animal: dict(enumerate(bouts))},
    video_file="recording.mp4",
    n_nodes=9,   # the number of body points
    behaviour_schema=LabelTable,
)
```

## Good to know

> [!IMPORTANT]
> Detecting again replaces all bouts of the animal that have no label, also those you marked by hand. Bouts with a label
> stay as they are. So give your own bouts a label before you detect again.

- Each run finds the bouts of one animal. For the next one, choose it in **Individual** and detect again. The bouts of the
  other animals stay.
- If an animal does not move at all in more than half of the recording, changing the threshold may change nothing. Every
  movement then stands out.
- **Save Session** in the **Data** panel keeps the bouts.
- To find and label the bouts of many files with a trained decoder, see [Process many recordings](batch-processing.md).

## Next

[Give the bouts a label](annotate-behaviours.md)

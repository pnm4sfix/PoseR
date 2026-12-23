# Check a decoder

This guide is for people with a trained decoder who want to know how often it is correct. At the end you have a score for each
behaviour and a table that shows which behaviours the decoder mixes up.

You need a recording whose bouts you [labelled by hand](annotate-behaviours.md). Take one that the decoder was not trained on.
Otherwise you only learn how well it remembers its examples.

## In napari

First [predict the behaviours](predict-behaviours.md) of the recording with the decoder. Then close the other panels, and open
**Plugins → PoseR → PoseR — Metrics**.

![Choosing the predictions, the labels of a person and the names of the behaviours, then reading the score](../assets/demos/check-a-decoder.gif)
*Checking a published decoder with the test recording. Both are older than the steps below, so other kinds of files are chosen in steps 2 and 3. The windows for choosing files are not shown. PoseR 0.0.1b8.dev*

1. Beside **Predictions**, click **Browse…** and choose the `<name>_predictions.npy` file that you saved.
2. Beside **Hand labels**, click **Browse…** and choose the `<name>_labels.npy` file of the recording. Its
   `<name>_schema.json` file must be in the same folder.
3. Beside **Class names**, click **Browse…** and choose your decoder, the `.ckpt` file. It holds the names of the behaviours. For an
   older decoder without names, set the file type to **Decoder config** and choose the `decoder_config.yml` of its training.

The score appears by itself as soon as all three are there.

If you opened the **Metrics** panel before you predicted, also if you hid it then, it has the predictions and the names already. Only
step 2 is left, and step 3 for an older decoder without names.

## The panel

<img src="../assets/ui/metrics-panel.png" width="520" alt="The Metrics panel with numbers: the score of a published decoder on 61 bouts"><br>
*The Metrics panel with a published decoder and the test recording. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Predictions** | From the **Inference** panel, or a `_predictions.npy` file |
| 2 | **Hand labels** | A `_labels.npy` file, or a `_classification.h5` file |
| 3 | **Class names** | The names of the behaviours, from the decoder or its `decoder_config.yml` |
| 4 | **Score** | Compares the predictions with your labels again |
| 5 | Result | How many bouts were compared, and the two scores for all of them |
| 6 | **Show** | Numbers of bouts, or percent of each true behaviour |
| 7 | Confusion matrix | Which behaviour was taken for which |
| 8 | Table | The scores of each behaviour |
| 9 | **Export PNG + CSV…** | Saves the picture and the numbers |

## What the numbers mean

PoseR compares bouts, not single frames. Each bout that you labelled gets one prediction: the behaviour that the decoder saw in
most of its frames. All scores go from 0 to 1, and 1 is best.

| | |
|-|-|
| **accuracy** | The share of bouts to which the decoder gave the same behaviour as you |
| **balanced accuracy** | The average of the **Recall** of all behaviours that you labelled. A rare behaviour counts as much as a common one |
| **Precision** | Of the bouts that the decoder called `forward`, the share that are `forward` |
| **Recall** | Of the bouts that you called `forward`, the share that the decoder found |
| **F1** | Precision and recall in one number. It is high only if both are high |
| **Support** | How many bouts of this behaviour you labelled |

In the picture, the decoder found all 5 bouts that are `forward`: the recall is 1. But it called 3 more bouts `forward`, so the
precision is 5 of 8, or 0.625.

Look at accuracy and balanced accuracy together. In the picture, 56 of the 61 bouts are `right`. A decoder that always answers
`right` would have an accuracy of 0.918 here, but a balanced accuracy of only 0.5, because it finds no `forward` at all.

A small **Support** makes a score uncertain. With 5 bouts, one mistake changes the recall by 0.2.

### The confusion matrix

This is number 7 in the picture. Each row is a behaviour that you labelled. Each column is a behaviour that the decoder
predicted. The bouts on the line from the top left corner to the bottom right corner are correct. All others are mistakes.

In the picture, the lowest row holds the 56 bouts that a person called `right`. The decoder found 53 of them and took 3 for
`forward`. The row `left` is empty, because the person saw no turn to the left.

## Export

**Export PNG + CSV…** asks for one name and saves three files. They go to `metrics` in
[PoseR's data folder](../reference/file-formats.md#where-generated-files-are-saved), unless you choose another
folder:

- `<name>.png`: the confusion matrix as you see it
- `<name>_metrics.csv`: the scores
- `<name>_matrix.csv`: the confusion matrix as numbers of bouts

## In Python

```python
from pathlib import Path

import numpy as np
import torch
from poser import PoseR
from poser.core.scoring import class_names_from_checkpoint, read_labelled_frames, score_bouts

# The labels that you gave. The names come from fish01_schema.json beside it
bouts = read_labelled_frames(Path("fish01_labels.npy"))

# What the decoder says, one number per frame
predictions = PoseR().predict("fish01_pose.npy", checkpoint="my_decoder.ckpt")
frames = np.array(list(predictions.values()))

# The names of the behaviours that the decoder knows
checkpoint = torch.load("my_decoder.ckpt", map_location="cpu", weights_only=False)
names = class_names_from_checkpoint(checkpoint)

score = score_bouts(frames, bouts, names)
print(score.n_scored, score.accuracy, score.balanced_accuracy)
print(score.class_names)
print(score.confusion_matrix)
```

If the decoder stores no names, `names` is `None`. Then use `class_names_from_config` with its `decoder_config.yml`.

> [!IMPORTANT]
> `torch.load` with `weights_only=False` can run code that is hidden in a file. Open only decoders from people you trust. The
> panels read decoders in the same way.

## Good to know

- Only bouts are scored. If the decoder sees a behaviour outside your bouts, the score does not show it. Look at the
  [Ethogram](predict-behaviours.md#look-at-the-result) for that.
- In a `_labels.npy` file, bouts labelled `other` look like frames outside a bout, so they are not scored. Two bouts with the
  same label and no frame between them count as one.
- Names must be the same in your labels and in the decoder. Bouts with a name that the decoder does not know are `skipped`.
  Bouts of a behaviour that was left out of the training are `ignored`.
- With several animals in a file, the **Inference** panel sends the predictions of the first one. For another animal, choose
  its own `_predictions.npy` and `_labels.npy` files.
- When you activate another recording, the panel takes the old predictions and labels out.

## Next

[Label more bouts, with the decoder's help](annotate-behaviours.md#let-a-decoder-label-first) and train again.

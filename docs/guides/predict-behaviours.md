# Predict behaviours

This guide is for people with a pose file and a trained **decoder**, the network that recognises behaviours. At the end you
have one behaviour for every frame of the recording.

![A decoder labels a recording, and the Ethogram shows its answers below the labels of a person](../assets/demos/predict-behaviours.gif)
*A published decoder finds the behaviours of the test recording. The waiting, two minutes, is shortened. The windows in which you choose a file are not shown. PoseR 0.0.1b8.dev*

You need a decoder file that ends in `.ckpt`, for example from [your own training](train-a-model.md). It must have been trained
on the same body points, in the same order, as those in your pose file.

## In napari

Activate a pose file in the **Data** panel ([Load your data](load-data.md)), and close this panel. Open
**Plugins → PoseR → PoseR — Ethogram**, and hide it with the second button in its title. A hidden panel still receives the
predictions, but only if you opened it before you predict. Then open **PoseR — Inference** and choose **Behaviour Decoding** under
**Mode**.

1. Click **Browse for checkpoint (.ckpt)…** and choose the decoder
   ([where a training saves it](../reference/file-formats.md#where-generated-files-are-saved)).
2. Click **▶ Predict behaviours (active file)** and choose where to save the result. Wait until the text field says `done`.
3. Close the **Inference** panel, and choose **PoseR — Ethogram** in the menu again. Your own labels are in the upper row, the
   answers of the decoder in the lower one. Play the video or move the slider: the white line shows where you are.

Is the upper row empty, although you gave labels? Open the **Annotation** panel once: the labels come from there. You do not need
the button **Refresh Ethogram**.

The **Ethogram** opens on the right, where it is too narrow for the names of its rows. Drag it by its title to the lower edge of
the window. In the film, it was moved there before.

## The Inference panel

<img src="../assets/ui/decode-page.png" width="480" alt="The page Behaviour Decoding with numbers"><br>
*The Inference panel, page Behaviour Decoding. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Mode** | Choose **Behaviour Decoding** |
| 2 | **Browse for checkpoint (.ckpt)…** | Loads the decoder. The name of the file appears above |
| 3 | **▶ Predict behaviours (active file)** | Labels every frame of the active recording |
| 4 | **▶▶ Predict behaviours (all session files)** | Does the same for all pose files in the **Data** panel and saves the results in one folder |
| 5 | Messages | What was loaded and saved, how many frames each behaviour has, and any problem |
| 6 | **Export predictions (JSON)…** | Saves the predictions that the other panels received last, as a `.json` file |

## Look at the result

An ethogram is a strip that shows which behaviour happens when.

![The Ethogram panel with numbers: the labels of a person in the upper row, the answers of a decoder in the lower one](../assets/ui/ethogram-panel.png)
*The Ethogram panel with the test recording and a published decoder. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Annotations** | Where your own labels come from: the **Annotation** panel, or a `_labels.npy` file |
| 2 | **Predictions** | Where the predictions come from: the **Inference** panel, or a `_predictions.npy` file |
| 3 | Colours | The colour of each behaviour, one line for each row |
| 4 | The two rows | Your labels above, the predictions below. The white line is the frame in the viewer |
| 5 | Frame | The label (`Ann`) and the prediction (`Pred`) of this frame |

### What the colours mean

Every colour stands for a number, and labels and decoder can have different numbers for the same behaviour. **So compare the
names, not the colours.** In this picture, red means `other` in the upper row, but `forward` in the lower one:

| | Upper row: the labels of a person | Lower row: the decoder |
|-|-|-|
| `forward` | orange, number 3 | red, number 0 |
| `right` | purple, number 4 | blue, number 2 |
| `other`: every frame outside a bout | red, number 0 | the decoder does not know it |
| a bout without a label | grey | |

This decoder does not know `other`, so it gives the fish a behaviour also while it rests. Only its answers inside the bouts
can be compared with the labels. Its list also holds `left` and `unclassified`, which it never answered here.

A decoder takes the names and numbers from the labels that it was trained with, or from its config. If your labels here have
the same numbers, the colours are the same in both rows, too.

A name like `cls2` means that the decoder does not hold the name of behaviour 2, and the line of colours for the predictions
is empty. The published decoder in the film is like this. For the picture,
[`poser model repair`](../reference/cli.md#poser-model-repair) has given it the names from its `decoder_config.yml`. Decoders
that you train yourself hold the names.

## In the terminal

For a pose file from DeepLabCut, SLEAP or PoseR:

```bash
poser predict new_recording.h5 --checkpoint my_decoder.ckpt
```

This labels the first animal in the file. `--individual` with a name takes another one.

For a `_pose.npy` file, as the **Annotation** panel saves it:

```bash
poser predict-npy recording_01_pose.npy --checkpoint my_decoder.ckpt
```

This labels every animal in the file. All options are in the [list of commands](../reference/cli.md).

## In Python

```python
from collections import Counter
from poser import PoseR

predictions = PoseR().predict("new_recording.h5", checkpoint="my_decoder.ckpt")

print(predictions[0])                  # the number of the behaviour in the first frame
print(Counter(predictions.values()))   # how many frames each behaviour has
```

`predictions` holds one number for every frame of the first animal. `individual="name"` takes another animal.

## Where the results are

The files are in `predictions` in [PoseR's data folder](../reference/file-formats.md#where-generated-files-are-saved),
unless you choose another place. `<name>` is the name of the pose file. `poser predict-npy` leaves out `_pose` at its end.

| Made by | File | What is in it |
|-|-|-|
| **Inference** panel, `poser predict-npy` | `<name>_predictions.npy` | One number per frame |
| | `<name>_predictions.csv` | The same as a table: `frame`, `predicted_label` |
| `poser predict` | `<name>.predictions.json` | The same as pairs of frame and number |

For a file with several animals, the panel and `poser predict-npy` save the files of each animal on its own,
`<name>_<animal>_predictions.npy` and `.csv`. The first frame is 0. The numbers are those that the behaviours had in
the training of the decoder.

## Good to know

- With several animals in a file, the **Ethogram**, **Metrics** and **Annotation** panels receive the predictions of the
  first one. The upper row of the **Ethogram** belongs to the animal of the bout that is chosen in the **Annotation**
  panel. Choose a bout of the first animal to compare the two rows.
- Read the messages with the word `Warning`. They say, for example, when your poses look very different from those that the
  decoder learned from.
- Every frame gets a behaviour, also when the animal does nothing. If you want a label for each bout, use
  [Label bouts from predictions](annotate-behaviours.md#let-a-decoder-label-first) or
  [process your recordings in one go](batch-processing.md).

## Next

- [Check how good the decoder is](check-a-decoder.md)
- [Process many recordings](batch-processing.md)

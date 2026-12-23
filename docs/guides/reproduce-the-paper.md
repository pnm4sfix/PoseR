# Reproduce the paper

This guide is for people who want to check the published decoders themselves. At the end you have the accuracy of a decoder on
its published test set, and a table that shows which behaviours it confuses.

A **test set** holds examples that a decoder did not see in its training. The published test sets are clips: short pieces cut
out of recordings, one behaviour each. The panels in napari and `poser predict-npy` read whole recordings, so they cannot open
these files. A short Python script scores them instead.

## Get the files

1. Install PoseR ([Install PoseR](install.md)).
2. Download `BehaviourModels.zip` from [release v0.0.1b4](https://github.com/pnm4sfix/PoseR/releases/tag/v0.0.1b4) and unpack
   it. It holds the decoders, in the folder `BehaviourModels/preprint`.
3. Download the test sets from
   [Google Drive](https://drive.google.com/drive/folders/1johMxAMzH8rN757wKdvW1nH694qHayFS?usp=sharing).
4. Make a new folder. Copy the decoder `zeblr.ckpt` and the folder `ZebLR` into it.

The folder of a test set holds the clips (`Zebtest.npy`), the right answers (`Zebtest_labels.npy`) and the settings
(`decoder_config.yml`). The files are called `Zebtest` for every animal, also for mice.

## Score a decoder

Save this as `score.py` in the new folder:

```python
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from poser.core.settings import resolve_device
from poser.models.registry import load_model

DECODER = "zeblr.ckpt"
CLIPS = "ZebLR/Zebtest.npy"
LABELS = "ZebLR/Zebtest_labels.npy"
BEHAVIOURS = ["forward", "left", "right"]

device = resolve_device()
decoder = load_model("st_gcn_3block", checkpoint=DECODER).eval().to(device)
clips = np.load(CLIPS)
labels = np.load(LABELS)

predictions = []
with torch.no_grad():
    for start in range(0, len(clips), 16):
        batch = torch.tensor(clips[start : start + 16], dtype=torch.float32)
        predictions += decoder(batch.to(device)).argmax(dim=1).tolist()

print(f"{len(clips)} clips, accuracy {accuracy_score(labels, predictions):.3f}")
print(
    classification_report(
        labels,
        predictions,
        labels=range(len(BEHAVIOURS)),
        target_names=BEHAVIOURS,
        digits=3,
    )
)
print(confusion_matrix(labels, predictions))
np.save("predictions.npy", predictions)
```

Open a terminal in this folder, activate the environment of PoseR and run the script:

```bash
conda activate PoseR
python score.py
```

After some messages it prints:

```
177 clips, accuracy 0.904
              precision    recall  f1-score   support

     forward      0.781     0.943     0.855        53
        left      0.889     0.889     0.889         9
       right      0.981     0.887     0.932       115

    accuracy                          0.904       177
   macro avg      0.884     0.906     0.892       177
weighted avg      0.916     0.904     0.906       177

[[ 50   1   2]
 [  1   8   0]
 [ 13   0 102]]
```

- **accuracy** is the share of clips that the decoder got right.
- **precision** is the share of the clips called "left" that really are "left". **recall** is the share of the real "left" clips that
  were found. **f1-score** combines the two.
- **support** is the number of clips.
- The last table counts the clips. Each row is a real behaviour, each column is the answer of the decoder. Here 13 clips of
  "right" were called "forward".

The answers for all clips are saved in `predictions.npy`.

## Score another decoder

Change the four lines that begin with a name in capital letters. These two decoders were scored with this script and PoseR 0.0.1b8.dev:

| Test set | `DECODER` | Folder in `CLIPS` and `LABELS` | `BEHAVIOURS` | Clips | Accuracy |
|-|-|-|-|-|-|
| Zebrafish larvae | `zeblr.ckpt` | `ZebLR` | `forward`, `left`, `right` | 177 | 0.904 |
| Mice in an open field | `oftfull.ckpt` | `OFT/full` | `supported`, `unsupported`, `grooming` | 255 | 0.839 |

The mouse test set has only 7 clips of grooming, so the numbers for grooming say little.

## Good to know

- Some decoders were saved on Windows and store a Windows file path, for example `flyvfly.ckpt` and `calms21.ckpt`. On a Mac or on
  Linux they stop with "cannot instantiate 'WindowsPath' on your system".
- The clips of `ZebLR` and `OFT/full` are centred and turned already. The settings of `FlyVFly` ask for these steps
  (`transform: ["center", "align"]`), and this script does not do them.
- `ZebRep` has no file with the right answers, so it cannot be scored this way.
- If the graphics card runs out of memory, write a smaller number than 16 in the script, in both places.

## Next

[Check a decoder on your own recordings](check-a-decoder.md)

# Add a model

This guide is for people who write Python and want to train a network of their own with PoseR. At the end
`architecture: small_cnn` in a config trains your network on PoseR's training files.

> [!IMPORTANT]
> This is for training. The **Inference** panel, `poser predict` and `poser batch` decode with the built-in network only.
> [Use the trained network](#4-use-the-trained-network) shows how to use yours in Python.

## From a class to a trained network

### 1. Write the class

A model is a class based on `BasePoseModel`, which is a [Lightning](https://lightning.ai/docs/pytorch/stable/) module. Save
this small example as `my_package/small_cnn.py`:

```python
import torch
from torch import nn
from torch.nn import functional as F

from poser.models.base import BasePoseModel
from poser.models.registry import register_model


@register_model("small_cnn", description="Two convolutions over time")
class SmallCNN(BasePoseModel):
    MODEL_NAME = "small_cnn"
    MODEL_VERSION = "1.0"

    def __init__(self, num_class=2, num_nodes=9, in_channels=3, **kwargs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels * num_nodes, 64, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, num_class),
        )

    def forward(self, x):
        n, c, t, v, _ = x.shape  # clips, channels, frames, body points, animals
        x = x[..., 0].permute(0, 1, 3, 2).reshape(n, c * v, t)
        return self.layers(x)  # one score per clip and behaviour

    def _loss(self, batch, name):
        clips, labels = batch
        labelled = labels >= 0  # -1 is a frame without a label
        if not labelled.any():
            return None
        loss = F.cross_entropy(self(clips[labelled]), labels[labelled])
        self.log(name, loss, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train_loss")

    def validation_step(self, batch, batch_idx):
        self._loss(batch, "val_loss")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)
```

What PoseR expects from the class:

- `__init__` takes `num_class`, `num_nodes`, `in_channels` and `layout` (the skeleton). Here `**kwargs` catches `layout`.
- `forward` gets clips of the shape (clips, channels, frames, body points, animals) and returns one score per behaviour.
- `validation_step` logs `val_loss`. PoseR uses it to choose the best checkpoint and to stop the training.
- Labels of `-1` mark frames without a label. Leave them out of the loss.

### 2. Tell PoseR where it is

PoseR finds models in installed packages. Put an empty file `__init__.py` into `my_package`, and save this as
`pyproject.toml` beside the folder:

```toml
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "my-package"
version = "0.1"

[project.entry-points."poser.models"]
small_cnn = "my_package.small_cnn:SmallCNN"

[tool.setuptools]
packages = ["my_package"]
```

Install the package into the environment of PoseR, in the folder of `pyproject.toml`, and look at the list of models:

```bash
pip install -e .
poser model list
```

`small_cnn` is now in the table. The name comes from `MODEL_NAME` in the class.

### 3. Train it

Name the model in the config:

```yaml
model:
  architecture: small_cnn
  num_class: 4
```

Then [train as usual](train-a-model.md), in the **Train** panel or in the terminal:

```bash
poser train day1_pose.npy day2_pose.npy \
    --config decoder_config.yml \
    --name small_cnn_v1 \
    --output runs
```

`batch_size`, `max_epochs` and `early_stopping_patience` work as for the built-in network. `learning_rate`, `scheduler` and
`class_weights` do not reach your class. The example sets its learning rate in `configure_optimizers`. If your class needs the
whole config, give it a class method `from_training_config(cls, config)`. PoseR then calls this method to build the network.

### 4. Use the trained network

`load_model` builds the class and loads the weights. Give it the same numbers as in the training. `prepare_dataset` cuts the
recordings into clips and splits them into two parts. With the files and the config of the training, the second part holds the
clips that were kept for checking.

```python
from poser.models.registry import load_model
from poser.training.config import TrainingConfig
from poser.training.data_prep import prepare_dataset

model = load_model(
    "small_cnn",
    checkpoint="runs/small_cnn_v1/checkpoints/last.ckpt",
    num_class=4,
    num_nodes=9,
)
config = TrainingConfig.from_yaml("decoder_config.yml")
_, clips_for_checking = prepare_dataset(["day1_pose.npy", "day2_pose.npy"], config)

for clips, labels in clips_for_checking:
    print(model.predict_step(clips)["preds"], labels)
```

## Next

[How the code is built](../explanation/architecture.md)

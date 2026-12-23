# Configuration

<!-- Written by docs/make_reference.py. Change docs/templates/configuration.txt or the models in the code, not this page. -->

This page is for people who train a decoder and want to know what a line in `decoder_config.yml` does and which values
it can have.

[`poser init`](cli.md#poser-init) writes a first `decoder_config.yml`, and any text editor can change it. To use it, choose it in the
**Train** panel with **Browse config YAML…**, or give it to `poser train` with `--config`
([Train a decoder](../guides/train-a-model.md)). In Python, `TrainingConfig.from_yaml("decoder_config.yml")` reads the file.

<!-- figure: settings -->

## Every setting

You can leave out every line: PoseR then uses the default value from the tables below. Body points and behaviours are
counted from 0.

<details>
<summary>An example with all settings, for zebrafish with four behaviours</summary>

```yaml
species: zebrafish
run_name: zebrafish_v1
output_dir: poser_runs

model:
  architecture: st_gcn_3block
  layout: zebrafish
  num_class: 4
  num_nodes: 9
  in_channels: 3
  edge_importance_weighting: true
  dropout: 0.5

data:
  fps: 25
  T: 100
  T2: 100
  C: 3
  M: 1
  denominator: 100.0
  confidence_threshold: 0.6
  center_data: true
  align_data: true
  center_node: 5
  head_node: 0
  transforms: [center, align, pad]
  labels_to_ignore: []
  ideal_sample_no: null
  T_method: pad

trainer:
  max_epochs: 200
  batch_size: 32
  val_split: 0.2
  accelerator: auto
  devices: auto
  precision: "32"
  early_stopping_patience: 20
  gradient_clip_val: 1.0
  log_every_n_steps: 10
  seed: 42
  weighted_random_sampler: true
  class_weights: null

optimiser:
  learning_rate: 0.001
  weight_decay: 0.0001
  scheduler: cosine
  warmup_epochs: 5
  auto_lr: false

augmentation:
  rotate: true
  rotate_max_deg: 30.0
  jitter: true
  jitter_sigma: 2.0
  scale: true
  scale_range: [0.0, 3.0]
  shear: false
  shear_max: 1.0
  roll: false
  fragment: false

behaviour_schema:
  labels:
    0: other
    1: swim
    2: freeze
    3: turn
```

</details>

## General settings

These lines stand at the start of the file, outside every section.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `output_dir` | `"poser_runs"` | text | Not used by poser train and the Train panel: poser train has --output for this |
| `run_name` | `"run"` | text | The folder of this training |
| `species` | `"zebrafish"` | text | A note for yourself, PoseR does not use it |

## model

The network and the skeleton it works on. [Skeletons](skeletons.md) explains the names for `layout`.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `architecture` | `"st_gcn_3block"` | text | A name from: poser model list |
| `layout` | `"auto"` | text or list of pairs of numbers | The skeleton: a name from poser skeleton list, or pairs of connected body points such as [[0, 1], [1, 2]]. "auto" connects every point with every other one |
| `in_channels` | `3` | whole number at least 1 | Values per body point, as C in data. If the two differ, the smaller one counts |
| `num_class` | `2` | whole number at least 2 | Number of behaviours, "other" included |
| `num_nodes` | `9` | whole number at least 2 | Number of body points. A named skeleton brings its own number; "auto" takes it from the training files |
| `edge_importance_weighting` | `true` | `true` or `false` | Let the network learn how much each connection between body points matters |
| `dropout` | `0.5` | number at least 0, at most 1 | Share of values in the middle of the network that are left out at random while it trains |

## data

How a recording is cut into **clips**, the short pieces that the network sees, and how the clips are prepared.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `fps` | `25` | whole number at least 1 | Frames per second of the source video |
| `T` | `100` | whole number at least 2 | Length in frames of the piece that is cut out around a frame or from the middle of a bout |
| `T2` | `100` | whole number at least 2 | Length in frames of the clip that the network sees. A shorter piece is repeated, a longer one is cut |
| `C` | `3` | whole number at least 1, at most 3 | 2 is x and y, 3 is x, y and confidence |
| `M` | `1` | whole number at least 1 | Animals per clip. Leave it at 1: labelled bouts hold one animal each |
| `denominator` | `100.0` | number above 0 | Used by T_method "window" only. Not larger than fps |
| `confidence_threshold` | `0.0` | number at least 0, at most 1 | Body points with a lower confidence count as missing, and detected bouts with a lower median confidence are left out. 0 keeps everything |
| `center_data` | `true` | `true` or `false` | Move the animal to the middle, so that its place in the picture does not matter |
| `align_data` | `true` | `true` or `false` | Turn the animal so that its head points up at the start of the clip |
| `center_node` | `0` | whole number at least 0 | The body point that is moved to the middle. Without center_node and head_node, both come from a named skeleton |
| `head_node` | `0` | whole number at least 0 | The body point that is turned to point up. If it is the same as center_node, the animal is not turned |
| `transforms` | `["center", "align", "pad"]` | list of texts | Steps for every clip, in any order: "center", "align", "flipy" (mirror y), "pad" (repeat), "pad_flip" (repeat forwards and backwards) |
| `labels_to_ignore` | `[]` | list of texts | Names of behaviours to leave out of training |
| `ideal_sample_no` | `null` | whole number or `null` | Number of clips in one epoch, if weighted_random_sampler is on. null takes as many as there are for training |
| `T_method` | `"pad"` | `"pad"`, `"window"` | "pad" cuts pieces of T frames, "window" cuts pieces of 2 * int(fps / denominator) frames |

## trainer

How long and on what the network trains. An **epoch** is one round of training.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `max_epochs` | `200` | whole number at least 1 | Most epochs of a training. In one epoch the network sees as many clips as there are for training |
| `batch_size` | `32` | whole number at least 1 | Number of clips the network sees at a time. A smaller number needs less memory |
| `val_split` | `0.2` | number above 0, below 1 | Share of the clips that is kept apart to check the decoder during training |
| `accelerator` | `"auto"` | text | What computes, for example "cpu", "gpu" or "mps". "auto" lets PyTorch Lightning choose |
| `devices` | `"auto"` | whole number or text | How many of these devices are used. "auto" lets PyTorch Lightning choose |
| `precision` | `"32"` | `"32"`, `"16-mixed"`, `"bf16-mixed"` | Bits per number. The two "mixed" values use 16 bits where possible |
| `early_stopping_patience` | `20` | whole number at least 1 | Stop when the validation loss has not improved for this many epochs |
| `gradient_clip_val` | `1.0` | number at least 0 | Largest size of one learning step's gradient. 0 sets no limit |
| `log_every_n_steps` | `10` | whole number at least 1 | Write to the training log after this many batches |
| `seed` | `42` | whole number | Start of the random numbers, which also choose the clips that are kept apart |
| `weighted_random_sampler` | `true` | `true` or `false` | Show rare behaviours as often as common ones |
| `class_weights` | `null` | list of numbers above 0 or `null` | One weight above 0 for each behaviour, such as [1.0, 2.5, 1.0, 1.0], on top of weighted_random_sampler |

## optimiser

How fast the network learns.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `learning_rate` | `0.001` | number above 0 | Size of the learning steps |
| `weight_decay` | `0.0001` | number at least 0 | How strongly large weights in the network are held back |
| `scheduler` | `"cosine"` | `"cosine"`, `"step"`, `"reduce_on_plateau"`, `"none"` | How the learning rate changes during training. "cosine": rises for warmup_epochs, then falls slowly to zero. "step": is divided by 10 after each third of max_epochs. "reduce_on_plateau": is halved when the validation loss has not improved for more than 5 epochs. "none": stays the same |
| `warmup_epochs` | `5` | whole number at least 0 | Used by "cosine" only |
| `auto_lr` | `false` | `true` or `false` | Search for a learning rate before the training and use it instead of learning_rate |

## augmentation

Random changes to every clip, new each time it is trained on. They show the network more variety than was recorded.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `rotate` | `true` | `true` or `false` | Turn the animal |
| `rotate_max_deg` | `30.0` | number | Largest turn to either side, in degrees |
| `jitter` | `true` | `true` or `false` | Shift every body point on its own |
| `jitter_sigma` | `2.0` | number | Largest shift along x and along y, in pixels |
| `scale` | `true` | `true` or `false` | Make the animal smaller or larger |
| `scale_range` | `[0.0, 3.0]` | pair of numbers | Smallest and largest factor; 1 keeps the size, 2 doubles it |
| `shear` | `false` | `true` or `false` | Slant the animal |
| `shear_max` | `1.0` | number | Largest slant: how many pixels a point moves sideways for each pixel of distance from the centre |
| `roll` | `false` | `true` or `false` | Shift the clip in time by up to 20 frames; what leaves at one end comes back at the other |
| `fragment` | `false` | `true` or `false` | Cut a random piece of 10 to 60 frames, or up to the end of the clip, and repeat it to the length of the clip |

## behaviour_schema

The names of the behaviours. For `*_pose.npy` files you can leave this section out: the names then come from the
`*_schema.json` files next to them.

| Setting | Default | Allowed values | Meaning |
|-|-|-|-|
| `labels` | `{}` | `number: name` lines | Number and name of every behaviour, as in the Annotation panel. 0 is every frame outside a bout |

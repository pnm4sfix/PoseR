# PoseR

<img src="docs/assets/logo.png" width="360" alt="The logo of PoseR">

[![License BSD-3](https://img.shields.io/pypi/l/PoseR.svg?color=green)](https://github.com/pnm4sfix/PoseR/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/PoseR-napari.svg?color=green)](https://pypi.org/project/PoseR-napari)
[![Python Version](https://img.shields.io/pypi/pyversions/PoseR-napari.svg?color=green)](https://python.org)
[![tests](https://github.com/pnm4sfix/PoseR/workflows/tests/badge.svg)](https://github.com/pnm4sfix/PoseR/actions)
[![codecov](https://codecov.io/gh/pnm4sfix/PoseR/branch/main/graph/badge.svg)](https://codecov.io/gh/pnm4sfix/PoseR)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/PoseR)](https://napari-hub.org/plugins/PoseR)

A deep learning toolbox for decoding animal behaviour, as a plugin for [napari](https://napari.org), a free program that shows
videos and images.

![A tour of PoseR in napari: body points on a zebrafish larva, a bout that gets a label, the behaviours of a whole recording, and eight calves with their names](docs/assets/demos/overview.gif)
*What does the animal do, and which animal is it? The two coloured rows show a whole recording: above the labels of a person, grey where there is none, and below those of a trained decoder. The calves are named after their coats. A person named each of them in two pieces of the video, and PoseR named them in all others. PoseR 0.0.1b8.dev*

Video of the calves: [8-Calves](https://huggingface.co/datasets/tonyFang04/8-calves), Fang, Hannuna and Campbell,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The outlines were made with SAM 2.

PoseR finds the body points of animals in videos, or reads them from DeepLabCut and SLEAP. You label some examples of a
behaviour, PoseR learns them and finds them in all other recordings. In groups, it also learns which animal is which, if you
have the outline of every animal from another tool.

## Install

```bash
conda create -n PoseR python=3.10 -y
conda activate PoseR
pip install "git+https://github.com/pnm4sfix/PoseR.git"
poser install-torch
napari
```

`poser install-torch` finds your graphics card and installs the PyTorch that fits it. The panels are in the menu
**Plugins → PoseR**. The [install guide](docs/guides/install.md) explains every step.

## Use it

Follow the [quick start](docs/tutorials/quickstart.md) with a small recording that is ready for you, or do it in Python:

```python
from poser import PoseR

p = PoseR(config="decoder_config.yml")

# The body points, and the stretches in which something happens
coords = p.load("fish01_DLC.h5")
bouts = p.detect_bouts(coords)

# The behaviour in every frame
behaviours = p.predict(coords_data=coords, checkpoint="my_decoder.ckpt")

for bout in bouts:
    middle = (bout["start"] + bout["end"]) // 2
    print(bout["start"], bout["end"], behaviours[middle])
```

## Documentation

| | |
|-|-|
| [**Start here**](docs/index.md) | What PoseR can do, with a picture of every step |
| [**Quick start**](docs/tutorials/quickstart.md) | From a recording to its behaviours |
| **Guides** | [Load data](docs/guides/load-data.md) · [Find poses](docs/guides/find-poses.md) · [Find bouts](docs/guides/extract-bouts.md) · [Label](docs/guides/annotate-behaviours.md) · [Train](docs/guides/train-a-model.md) · [Predict](docs/guides/predict-behaviours.md) · [Check](docs/guides/check-a-decoder.md) · [Name animals](docs/guides/name-animals.md) · [Many recordings](docs/guides/batch-processing.md) |
| **How it works** | [Bouts](docs/explanation/bout-detection.md) · [Behaviours](docs/explanation/models.md) · [Animals](docs/explanation/identity.md) |
| **Reference** | [Commands](docs/reference/cli.md) · [Configuration](docs/reference/configuration.md) · [Files](docs/reference/file-formats.md) · [Python](docs/reference/python-api.md) · [Skeletons](docs/reference/skeletons.md) |

## Contributing

Contributions are very welcome. Run the tests with [tox](https://tox.readthedocs.io/en/latest/), and please make sure that the
coverage at least stays the same before you submit a pull request. [How the code is built](docs/explanation/architecture.md)
shows where things are.

If something does not work, please [file an issue](https://github.com/pnm4sfix/PoseR/issues) with a detailed description.

## License

PoseR is free and open source software under the terms of the [BSD-3](http://opensource.org/licenses/BSD-3-Clause) license.

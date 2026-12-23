# Install PoseR

This guide is for people who want to use PoseR on their own computer. At the end you can open the PoseR panels in napari.
napari is a program that shows videos and images. PoseR is an addition to it, a plugin, and installs napari for you.

You need [conda](https://docs.conda.io), a program that keeps the software of each project apart. You type the commands
below in a terminal. On Windows, use the Anaconda Prompt.

## 1. Make an environment

An environment is a separate place for PoseR and everything it needs.

```bash
conda create -n PoseR python=3.10 -y
conda activate PoseR
```

Type `conda activate PoseR` again in every new terminal before you use PoseR.

## 2. Install PoseR

You need only one of the following three ways. If you are not sure, take the first one.

This installs the newest version from GitHub, which these pages describe. It needs [git](https://git-scm.com).

```bash
pip install "git+https://github.com/pnm4sfix/PoseR.git"
```

There is also a package on PyPI, the public list of Python packages. It can be older than these pages:

```bash
pip install PoseR-napari
```

To change the code of PoseR, make a copy that you can edit:

```bash
git clone https://github.com/pnm4sfix/PoseR.git
cd PoseR
pip install -e .
```

> [!IMPORTANT]
> Do not use `pip install --user`, and activate the environment first. Otherwise the packages land in a place that every
> Python 3.10 on your computer reads, and they can disturb your other projects.

## 3. Install PyTorch for your graphics card

PoseR finds body points and recognises behaviours with networks: programs that learned from examples. PyTorch does their
calculations. An NVIDIA graphics card makes them faster. This command looks for the card and installs the PyTorch that fits
it. Without an NVIDIA card it installs the version for the processor.

```bash
poser install-torch
```

On a Mac, the command says `cpu`. That is normal: if the Mac has an Apple chip, PoseR uses its graphics processor by itself.

You can also choose the version yourself. Then run one of these commands **before** you install PoseR:

```bash
# NVIDIA card, CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# no NVIDIA card
pip install torch torchvision
```

CUDA is NVIDIA's software for calculations on the card. The [PyTorch page](https://pytorch.org/get-started/locally/) lists
the commands for other CUDA versions.

## 4. See that it works

```bash
poser --help
poser skeleton list
```

The first command lists what PoseR can do in the terminal. The second shows a table of the skeletons that PoseR knows. A
skeleton says which body points an animal has and how they are connected.

## 5. Open PoseR in napari

```bash
napari
```

The window of napari opens. PoseR is in its menu **Plugins → PoseR**, with one entry for each of its eight panels. On a Mac,
this menu is not in the window but at the top of the screen.

<img src="../assets/ui/plugins-menu.png" width="640" alt="The window of napari with the menu Plugins open. Its entry PoseR shows a second menu with the eight panels of PoseR, from PoseR — Data to PoseR — Identity"><br>
*The menu Plugins → PoseR in napari. PoseR 0.0.1b8.dev*

Click **PoseR — Data**. If a panel opens on the right side of the window, PoseR is ready. With this panel you
[open your recordings](load-data.md).

> [!NOTE]
> No window opens on Windows? Type `pip install PyQt5==5.15.11`. PyQt5 draws the windows, and its version 5.15.12 cannot
> open one there. The PoseR from GitHub leaves this version out by itself.

## Test data and trained models

They are attached to a [release on GitHub](https://github.com/pnm4sfix/PoseR/releases/tag/v0.0.1b4):

| File | Size | What it is | Who downloads it |
|-|-|-|-|
| `TestData.zip` | 52 MB | a video, its pose file and labelled bouts | you |
| `BehaviourModels.zip` | 76 MB | trained decoders, which recognise behaviours | you |
| `zeb.pt` | 89 MB | pose model for zebrafish larvae | PoseR |
| `fly3.pt` | 178 MB | pose model for flies | PoseR |
| `mouse7.pt` | 268 MB | pose model for mice | PoseR |
| `mouse13.pt` | 89 MB | pose model for mice | PoseR |

A pose model finds the body points of an animal in a video. PoseR downloads one when you first use it to
[find poses](find-poses.md), and keeps it for the next time. The file goes to the `weights` folder of Ultralytics, the
package that runs the pose models. The command `yolo settings` shows where that is, in the line `weights_dir`. If the line
says only `weights`, it is a folder inside the folder in which you started napari or PoseR.

## Next

- [Load your data](load-data.md)
- [From a recording to its behaviours](../tutorials/quickstart.md), with the test data

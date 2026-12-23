# Load your data

This guide is for people with videos, pose files or both. A pose file holds the body points of an animal over time.
PoseR can make one, and so can the programs DeepLabCut and SLEAP. At the end your recordings are in one list, and you can
see the points on the video.

![Opening the Data panel from the menu, adding a video and its pose file, showing both, and going to a frame](../assets/demos/load-data.gif)
*Opening a video and its body points. The windows in which you choose a file are not shown. PoseR 0.0.1b8.dev*

## In napari

Open **Plugins → PoseR → PoseR — Data**. On a Mac, the menu **Plugins** is at the top of the screen.

1. Click **Add Video(s)…** and choose one or more videos.
2. Click **Add Pose File(s)…** and choose one or more pose files.
3. Double-click a video in the list, and it opens. napari begins in the middle of the first recording that you open.
4. Double-click its pose file. The body points open, and the video disappears.
5. On the left, napari lists the points and the video as two **layers**. Click the eye of the video there, and you see both.
6. Go to a frame: beside the slider are two numbers. Double-click the left one, so that it is marked, type another number and press
   Enter.
7. Hold the right or the left arrow key to go through the recording. You can also move the slider.

With pose files only, leave out steps 1, 3 and 5. With videos only, leave out steps 2, 4 and 5.

The list in the panel is the **session**. It can hold many recordings, and one of them is active: the one the other panels work
with.

> [!TIP]
> - **The arrow keys do not work:** click the picture first.
> - **A part of the video is cut off:** click the house below the list of layers, and the whole video fits into the window. The mouse
>   wheel makes the picture larger or smaller.
> - **The picture is black:** the slider stays where it was, and this recording is shorter. Move the slider to the left.

## The panel

<img src="../assets/ui/data-panel.png" width="500" alt="The Data panel with numbers"><br>
*The Data panel. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Add Pose File(s)…** | Adds pose files from DeepLabCut, SLEAP or PoseR ([which files](../reference/file-formats.md#files-that-poser-reads)). |
| 2 | **Add Video(s)…** | Adds videos and TIFF stacks ([which files](../reference/file-formats.md#files-that-poser-reads)). |
| 3 | **Add Zarr Video…** | Adds a recording saved as a `.zarr` folder, also with several cameras. |
| 4 | **Add Folder of Pose Files…** | Adds every `.h5`, `.hdf5` and `.csv` file in a folder and the folders inside it. |
| 5 | The list | The recordings of the session. A video that belongs to an entry is in square brackets. |
| 6 | **Activate** | Opens the selected recording and hides the others. A double-click does the same. |
| 7 | **Mark Done** | Marks the selected recording as finished. |
| 8 | **Next Pending ▶** | Opens the next recording that is not done. After the last one it starts again at the top. |
| 9 | **Save Session**, **Load Session** | Saves the list with your work, and opens it another day. |

The signs in the list: ⚪ is waiting, 🟡 is active, 🟢 is done. The active recording is also in bold, so you still see it
when it is done.

**Remove** takes the selected recording off the list, with its bouts and labels. The file stays on your disk.

## See the video behind the points

A video and a pose file that you add are two entries in the session, and opening one hides the other. Open the video, then the
pose file, and click the eye of the video in napari's list of layers, as in step 5 above.

Does the video cover the points? The layers lie on top of each other like sheets. Drag the layer of the points above the video in
this list. This happens when the points were there before the video.

Poses that you [find with PoseR in napari](find-poses.md) join the entry of their video, so that one double-click opens both.

You can also write a session in which each pose file has its video. Run this Python code in the folder of the files:

```python
from pathlib import Path
from poser import SessionManager

session = SessionManager()
session.add(Path("fish01.h5").resolve(), Path("fish01.mp4").resolve())
session.add(Path("fish02.h5").resolve(), Path("fish02.mp4").resolve())
session.save("my_session.json")
```

Open `my_session.json` with **Load Session** in the **Data** panel.

## Recordings with several cameras

Zarr is a way to store large recordings as a folder. PoseR reads three shapes: (frames, height, width),
(frames, height, width, colours) and (frames, cameras, height, width, colours). With several cameras, every camera
becomes its own layer in napari, with a name that ends in `cam0`, `cam1` and so on.

## Save your work

**Save Session** writes a `.json` file. It keeps:

- where the pose files and videos are, which ones are done and which one was active;
- the bouts of each recording, with their animals and labels;
- the names of the labels, and the names that you gave in the Identity panel.

It does not hold the videos and pose files themselves. If you move them, PoseR cannot find them any more. It also does not
keep points that you moved by hand, or predictions of a decoder.

> [!IMPORTANT]
> PoseR does not save the session by itself. Click **Save Session** before you close napari. **Load Session** replaces the
> list that is open, without a question.

## Panels on a small screen

Every panel opens on the right, below the others. Two of them together need more height than a laptop screen has. The window then
becomes taller than the screen, and it stays so until you make it smaller again. You can:

- **Close a panel** with the first button in its title, the cross. The recordings, bouts and labels stay, because they belong to the
  session. The settings in the panel go back to their start values. Only **Identity** keeps everything. While a panel is
  working, hide it instead: the work goes on after closing, but the new panel does not show it.
- **Hide a panel** with the second button in its title. Choose it again in **Plugins → PoseR**, and it comes back as it was.
- **Move a panel** to another side of the window. Drag it by its title. napari opens it there the next time, too.
- **Put panels behind each other.** Drag the title of one panel to the middle of the other one. They become tabs, at the lower
  edge of the window.

<img src="../assets/ui/panels-as-tabs.png" width="800" alt="Left: the Analysis panel below the Data panel, with the pointer on its title. Right: the same two panels as tabs"><br>
*Two panels below each other, and the same two as tabs. PoseR 0.0.1b8.dev*

## Good to know

- **Add Folder of Pose Files…** does not look into the files. A table that is not a pose file is listed too, and gives an
  error when you open it. If DeepLabCut saved a recording as `.h5` and `.csv`, it is listed twice.
- Removing a recording leaves its layers in napari. Delete them in the layer list if they are in the way.

## Next

- With videos only: [Find poses](find-poses.md)
- With pose files: [Find bouts](extract-bouts.md)

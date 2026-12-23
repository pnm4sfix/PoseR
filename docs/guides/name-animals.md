# Name every animal

This guide is for people who filmed several animals together and want to know which one is which. You name some examples,
PoseR learns what each animal looks like and names all the others. At the end you have a table and a pose file that say
where every animal was.

![Calves in a barn. Each one has an outline in its own colour, and its name goes along with it](../assets/demos/name-animals-0-result.gif)
*This is the goal: every animal has its name, in the whole video. PoseR found the names with a number. Before that, only two examples of each calf had been named. PoseR 0.0.1b8.dev*

Video: [8-Calves](https://huggingface.co/datasets/tonyFang04/8-calves), Fang, Hannuna and Campbell,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The outlines were made with SAM 2.

The eight calves are named after their coats. **Belt** is white with a black belt, **Ring** is black with a thin white ring at the
shoulders, **Spots** is white with many black spots, and **Star** has a small white star on its black back. **Rear** is black with a white
rear end, **Patches** is black with two white patches, **Stripes** has broad black and white stripes, and **Black** is almost completely
black.

## What you need

- **A video** from a camera that does not move. The animals must look a little different, for example through marks on the
  fur, ear tags or their coat.
- **Masks**: the outline of every visible animal, about every 0.4 seconds. PoseR does not make masks. Another program has to,
  such as [SAM 2](https://github.com/facebookresearch/sam2). This is a job of its own, and nothing on this page works without
  it. If you do not write programs, ask a colleague for help and show them this list:
  - The masks are PNG or TIFF images with numbers in their names, such as `mask_0001.png`, or one TIFF file that holds them all. PoseR
    sorts the images by their names.
  - The first image belongs to the first frame of the video. The others follow at equal distances until the end, for example one
    every 8 frames. With one for every frame, PoseR uses two or three per second, and more if the animals run fast.
  - In an image, every animal has its own number and the background is 0. Or every animal has its own colour, and the background is
    black. Save the images without smooth edges and never as JPEG. Otherwise every shade would count as another animal, and PoseR
    refuses the images. Numbers and colours may change from image to image. The images may be smaller than the video if
    they have the same shape.
  - Or there is one `.npz` file for each animal ([what is in them](../reference/file-formats.md#named-animals)).
- **2 to 8 animals.** A graphics processor makes the training much faster.

## 1. Open the outlines

Open **Plugins → PoseR → PoseR — Data**, add the video and open it with a double-click. Close this panel with the cross in its
title: the video stays open, and the next panel gets the room. Then open **Plugins → PoseR → PoseR — Identity**.

![Opening the mask images, and typing the names of the eight calves](../assets/demos/name-animals-1-masks.gif)
*Steps 1 and 2: outlines and names. This barn has no hiding place, so the film ends before step 3. PoseR 0.0.1b8.dev*

1. Press **Open mask files…** and choose all your mask images at once: click one of them, and press Ctrl and A, on a Mac Command and A.
   After some seconds, PoseR draws a thin line around every animal.
2. Press **Add animal** until there is one row for each of yours. Double-click each name and type. The number of an animal is
   also its key.
3. If the animals have hiding places, press **Draw nests**. Click the corners of each one and press **Esc**. When all are
   drawn, press **Draw nests** again.

Between two mask images the lines stand still, so an animal that runs can be beside its line. This is normal. The films on this page
show only the frames that have a mask image. Look at an animal that rests: if its line is not on it either, the masks belong to
another video.

> [!NOTE]
> Are your outlines in napari already, for example because you corrected them there? Select this Labels layer in the list of layers
> and press **Use selected layer** instead. PoseR hides it and draws its own lines.

PoseR names only animals that have an outline. An animal that hides in a nest, or that the masks miss, has no name there.

## 2. Name some pieces

PoseR has cut the video into **pieces**. In a piece it followed one animal without doubt, so one key press names many pictures.
A **picture** is one outline: a piece of 14 pictures follows its animal through 14 mask images.

![Naming calves with the number keys, seen from near](../assets/demos/name-animals-2-name.gif)
*Naming the first pieces of the list. The first key press alone names a calf in 1,125 pictures, more than seven minutes of the video. PoseR 0.0.1b8.dev*

1. Zoom in: put the pointer on the video and turn the wheel of your computer mouse.
2. Choose the first piece in the list. The video goes to it, and the animal has a white line and a question mark.
3. Press the number of the animal. The next piece comes by itself, and the view goes along.
4. Or click an animal in the video and press its number. The view then stays where it is. **0** takes a name back.

Go on until every animal has about ten pieces: ten lines with its name and a ✓. The longest ones are at the top of the list and
help the most. The column **Examples** in the panel counts pictures, not pieces: here, ten pieces are 1,335 to 1,784 pictures for
each calf. Calves rest a lot. Animals that run more have shorter pieces. Fewer than ten can be enough: the film at the top of this
page needed only two of each calf.

> [!TIP]
> - **The mark is out of sight:** press **▶** below the video, or move the slider a little. The small arrows at its ends go frame
>   by frame. The question mark stays with the animal until its piece ends.
> - **You are not sure:** leave the piece out. PoseR believes every name that you give, and it does not need a name for every piece.
>   A wrong name spoils others too, and after the training the list does not show your own names any more. If you see a wrong one in
>   the video, click the animal and press the correct number.

## 3. Let PoseR name the others

![After the training, the calves that had no name get one, with a number](../assets/demos/name-animals-3-train.gif)
*From ten pieces of each calf to a name for every outline. This training took 13 minutes. PoseR 0.0.1b8.dev*

1. Press **Train and name**.
2. Wait. With a graphics processor, the first training takes several minutes. Without one it can take an hour or longer. Later
   ones take less. You can go on looking at the video.
3. Now every outline has a name, and a dot where PoseR thinks the head is. The number beside a name says how well the
   looks of the animal fit this name. A name without a number is one that you gave.

PoseR learns from animals that walk which end is the head. These calves mostly stand or lie, so the dot is often at the
wrong end ([how often](../explanation/identity.md#2-cut-out-with-the-head-to-the-right)).

These calves are easy to tell apart, because every coat is different. With animals that look more alike, expect lower numbers, a longer
list in part 4 and more wrong names.

## 4. Check the doubtful names and save

The list now starts with the pieces in which PoseR expects the most wrong pictures: long ones with some doubt, or short ones with
much doubt. Is it empty? Then no piece looks doubtful, and you can go on with step 5.

![Checking doubtful names from near, training again and saving](../assets/demos/name-animals-4-check.gif)
*Checking the names of the training in part 3. In the first six seconds of the video, PoseR had mixed up Stripes and Star. After the second training every name is correct, also that of the calf that was left out. PoseR 0.0.1b8.dev*

1. Zoom in, then choose the first piece in the list.
2. Look for the mark of the animal, as in part 2. Is the name correct? Press **Enter**.
3. Is the name wrong? Press the number of the correct animal.
4. After 20 to 30 answers, or at the end of the list, press **Train and name** again. PoseR also learns from your answers.
5. Press **Export names and positions…** and choose a folder that you will find again.

No mark in the whole piece? See who else is in sight, or play the video from a little earlier and look where the animal comes
from. Then click the line of the piece again before you press a key. If nothing helps, leave the piece out, without **Enter**.

**When are you finished?** When you hardly find a wrong name in the list any more. Then more answers change little. You do
not have to empty the list: it shows what may be wrong, not what is wrong, and often gets shorter only slowly.

> [!IMPORTANT]
> The list does not show everything. After a training, pieces of a single picture are not in it, for example while two animals
> touch. Their names can be wrong. The number is then often low, in the video and in the column `confidence` of the table.

## What you have at the end

PoseR writes two files. **The table** ends in `.csv` and opens in Excel or R. Every row is one outline, with its frame, name and
position in the video. The table from the film begins like this, with rounded numbers:

```text
frame animal confidence head_confidence head_x head_y centre_x centre_y tail_x tail_y
    0 Patches      1.00            0.58    152    495      222      421    292    347
    0 Stripes      1.00            0.90    519    426      645      496    772    566
    0 Belt         1.00            0.54    374    349      275      442    176    535
    0 Spots        0.82            1.00    414    181      336      222    259    263
    0 Ring         1.00            0.95    336     40      282       95    228    149
    0 Rear         1.00            0.79    591    195      567      148    544    102
    0 Star         0.15            0.94    598    323      624      377    650    432
    0 Black        1.00            0.97    502     34      443       39    384     43
    8 Stripes      1.00            0.93    519    425      649      497    779    569
```

If a wrong name is worse for you than a gap, leave out the rows with a low `confidence`.

**The pose file**, `<video>_identity_poser_coords.h5`, holds the head, the centre and the tail of every animal in every frame, for
scripts. In the **Data** panel it opens as three white dots for each animal, without the names:

<img src="../assets/ui/identity-tracks.png" width="800" alt="The saved pose file in the Data panel: three white dots for every calf"><br>
*The saved pose file over the video, from near ([how to see both](load-data.md#see-the-video-behind-the-points)). The dots were made larger for this picture. PoseR 0.0.1b8.dev*

This Python script says how much of the time every animal was seen, and how far it went. Save it as `way.py` in the folder of your
file, and write the name of your file into it. Then open a terminal, on Windows the Anaconda Prompt, and go to this folder with the
command `cd`, for example `cd Documents/calves`. Type `conda activate PoseR` and `python way.py`. It prints lines such as `Belt: seen in 100% of the frames, went 7,683 pixels`.

```python
import numpy as np
from poser.core.io import read_coords

coords = read_coords("calves.mp4_identity_poser_coords.h5")
for animal, points in coords.items():
    # 0 is the head, 1 the centre, 2 the tail
    x, y = np.asarray(points["x"])[1], np.asarray(points["y"])[1]
    way = np.nansum(np.hypot(np.diff(x), np.diff(y)))
    seen = np.isfinite(x).mean()
    print(f"{animal}: seen in {seen:.0%} of the frames, went {way:,.0f} pixels")
```

**Save Session** in the **Data** panel keeps the names that you gave, but not what the network has learned: another day, you
open the masks again and train once more, as long as the first time. So export before you close napari.

## The panel

<img src="../assets/ui/identity-panel.png" width="480" alt="The Identity panel with numbers"><br>
*The Identity panel after a training. If you do not see all of it, scroll. PoseR 0.0.1b8.dev*

| | | |
|-|-|-|
| 1 | **Open mask files…** | Opens the outlines from images or `.npz` files |
| 2 | **Use selected layer** | Takes the outlines from a Labels layer that you selected in napari |
| 3 | **Animals** | Key, name and named pictures of every animal. **Add animal** makes a new row |
| 4 | **Draw nests (optional)** | Lets you draw hiding places. An animal should come out of the nest in which it disappeared |
| 5 | The list | First the pieces to name, after a training the doubtful ones |
| 6 | **Train and name** | Learns from your names and names every other piece |
| 7 | Progress | What PoseR is doing, and what to do next |
| 8 | **Export names and positions…** | Saves the pose file and the table |

## Good to know

- The number beside a name goes from 0 to 1. It is not the chance that the name is correct
  ([what it means](../explanation/identity.md#what-the-number-beside-a-name-means)).
- Between two masks, the positions lie on a straight line. While an animal is hidden they are empty. That is good enough for
  places and distances, but too coarse for the automatic bout detection of the **Analysis** panel.
- A decoder reads only the body points that it learned from. So the **Inference** panel can decode the saved file only with a
  decoder that was trained on these three points.
- The method is new: see [how well it works](../explanation/results.md#names-of-animals) with
  different animals, and check the names of your own before you rely on them.

## Next

[How PoseR tells animals apart](../explanation/identity.md) shows what happens inside.

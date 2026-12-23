# Name every animal in a group video

This guide is for people who filmed several animals in one cage and want to know who is
who in every frame. You name some examples, PoseR learns what each animal looks like and
names all the others. At the end you have a pose file with one track per animal.

## What you need

- **A video** from a camera that does not move. The animals must look a little different,
  for example through marks on the fur, ear tags or their coat.
- **Masks**: the outline of every visible animal, about every 0.4 seconds. PoseR does not
  make masks. A tool such as SAM 2 can. PoseR reads them from
  - **PNG or TIFF images**, one file for every mask image or one TIFF file that holds them
    all. Every animal has its own number and the background is 0, or its own colour and the
    background is black. An animal may have another number or colour in the next image;
  - a napari **Labels layer** with one image per moment, with numbers as above;
  - or **.npz files**, one per animal, with `frame_ids`, `packed_masks` (from
    `np.packbits(..., bitorder="little")`), `mask_shape`, and `metadata_json` with
    `nframes`, the number of mask images, and `frame_stride`, the video frames from one
    image to the next.
- **2 to 8 animals.** A graphics processor makes the training much faster.

## Steps

1. Open **Plugins → PoseR → Data**, add the video and activate it.
2. Open **Plugins → PoseR → Identity**. Press **Open mask files…**, or select a Labels layer
   and press **Use selected layer**. The outlines appear in the video. If they do not lie on
   the animals, the masks belong to another video.
3. Type the names of the animals. Every animal has a digit key.
4. If the animals have hiding places, press **Draw nests**, click the corners of each one and
   press **Esc**. When all are drawn, press **Draw nests** again. An animal that disappears in
   a nest should come out of the same nest.
5. PoseR has cut the video into **pieces**. In a piece it followed one animal without doubt.
   Go down the list and press the digit of the animal, which names the whole piece. You can
   also click an animal in the video and press its digit. Name about ten pieces per animal.
6. Press **Train and name**. The first training takes several minutes, later ones less.
7. The list now starts with the pieces that probably hold the most wrong names. Press
   **Enter** if a name is right, the digit of another animal if it is wrong, or **0** to
   take your answer back. Then train again.
8. Press **Export names and positions…**. PoseR saves two files:
   - `<video>_identity_poser_coords.h5`: head, centre and tail of every animal. Add it in the
     Data panel to see every animal's track.
   - a table with the same name and the ending `.csv`: one row per outline, with its frame,
     name and position.

**Save Session** in the Data panel keeps the names that you gave. After loading the session,
open the masks again and train once more.

## Good to know

- The number beside a name goes from 0 to 1. It only puts the pieces in order. A name with
  0.6 is not right in 60% of the cases.
- The same animal cannot be in two places. If you give the same name twice in one frame,
  PoseR says so.
- Between two masks, the positions lie on a straight line. While an animal is hidden they
  are empty. That is good enough for places and distances, but too coarse for the automatic
  bout detection of the Analysis panel.
- Behaviour decoders need more body points than these three, so the Inference panel cannot
  decode the exported file.

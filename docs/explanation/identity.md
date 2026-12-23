# How PoseR tells animals apart

This page is for everyone who uses the [Identity panel](../guides/name-animals.md) and wants to know what happens after
**Train and name**. You need no mathematics.

![PoseR follows a calf, cuts calves out of the video, learns their looks and names, and names all eight calves](../assets/demos/how-animals-are-told-apart.gif)
*The five steps. The training is real, its thirteen minutes are shortened. PoseR does not show the cut-outs of step 2, they were opened in napari for this film. PoseR 0.0.1b8.dev*

Video: [8-Calves](https://huggingface.co/datasets/tonyFang04/8-calves), Fang, Hannuna and Campbell,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The outlines
were made with SAM 2.

The eight calves are named after their coats. **Belt** is white with a black belt, **Ring** is black with a thin white ring at
the shoulders, **Spots** is white with many black spots, and **Star** has a small white star on its black back. **Rear** is black
with a white rear end, **Patches** is black with two white patches, **Stripes** has broad black and white stripes, and **Black**
is almost completely black. The dataset says which calf is which in every image. The examples on this page were taken from it,
and PoseR's names were compared with it.

Five steps, one after the other:

1. PoseR **follows** every animal for as long as there is no doubt.
2. It **cuts out** every animal and turns it, so that its head points to the right.
3. It **learns the looks**: which pictures show the same animal. It needs no names for that.
4. It **learns the names** from your examples.
5. It **joins** everything to one path for every animal.

The first step happens when you open the outlines, the others after **Train and name**.

## 1. Follow, and stop when in doubt

<img src="../assets/ui/identity-1-pieces.png" width="800" alt="Six calves stand side by side at a fence. The black one between them has a white line. It steps back and keeps the line. Then another calf stands in its place, and no calf has a white line"><br>
*The white line marks the piece that was chosen. It stays with the black calf while the calves stand side by side, also when it steps back. The piece ends when it moves faster and another calf pushes in. PoseR 0.0.1b8.dev*

PoseR takes one mask image about every 0.4 seconds and leaves out those between them. If the animals move far in this time, it
leaves out fewer. It compares every image with the next one:

- **An animal rests.** Its new outline lies where the old one was, and no other outline has slipped into this place. So it is
  the same animal, also if it touches others. This is how PoseR follows calves that stand side by side for minutes.
- **An animal moves.** Then PoseR takes the closest outline.

PoseR stops when it cannot be sure:

- **An animal moves and touches another one.** Afterwards nobody can say from the outlines alone who is who.
- **An animal hides**, or no outline is close enough. From one mask image to the next, an animal is allowed to move 0.8 body
  lengths.
- **Two outlines are almost equally close.** The second one must be more than 1.5 times as far away as the closest one.

A stretch without doubt is a **piece**. PoseR prefers many short pieces to a few long ones, because you name a piece as a
whole. So a piece must never hold two animals. The recording in the pictures lasts 12 minutes and has 310 pieces, and
none of them holds two animals. The longest one lasts seven and a half minutes, and 141 have only one picture.

## 2. Cut out, with the head to the right

<img src="../assets/ui/identity-2-pictures.png" width="800" alt="On the left the video with four calves that look in four directions. On the right the same calves cut out, all with the head to the right"><br>
*Left: the video. Right: four calves that PoseR cut out of this frame. The colours show which cut-out belongs to which calf. PoseR 0.0.1b8.dev*

The network should look at the animal, and not at where it is or which way it runs. So PoseR turns every animal along its
body, brings all pictures of a recording to the same scale, and compares the brightness with the average of the animal's own
fur. A large animal stays larger than a small one. Everything outside the outline is removed. The pictures are grey: PoseR
does not use the colours of a video.

The video goes on between two mask images. So PoseR cuts the animal out of up to eight video frames around every mask image, and
judges them together.

An outline does not say which end is the head. PoseR finds out by itself: animals usually run head first. A small network
learns from the running animals what a head looks like, and then judges the ones that rest. The pictures of a piece help each
other. Where some doubt remains, PoseR looks at the picture both ways round when it names the animal.

This needs animals that run. These calves hardly do: they clearly walk in only 98 of 14,397 pictures, and in a fifth of these
they walk backwards, for example out of the row at the fence. So the head is on the wrong side in about 3 of 10 pictures, and in
the saved file head and tail are exchanged there. All the same, more than 99 of 100 names were correct.

PoseR never mirrors a picture. A mark on the left side would become a mark on the right side, and that can be another animal.

## 3. Learn the looks, without names

The network needs to know how many animals there are, but not who is who. The video itself is the teacher:

- Two pictures **from one piece** show the same animal.
- Two animals **in one moment** are different ones.

The network gets thousands of such pairs and learns to describe every picture with a list of 128 numbers, its **fingerprint**.
Pictures of one animal get similar fingerprints. PoseR does not show them either, only a bar that says how far it is.

Does this work without a single name? For this page, the network searched for the most similar pictures:

<img src="../assets/ui/identity-3-looks.png" width="800" alt="Eight rows. In every row one picture of a calf, and beside it six similar pictures. Every picture has the real name of its calf inside its frame"><br>
*Left: one picture of every calf, chosen at random. Right: the most similar pictures from six other pieces. The name and the colour of a frame say which calf is really in it. PoseR 0.0.1b8.dev*

46 of these 48 similar pictures show the same calf as the one on the left. In the whole recording it is 90 of 100. By chance it
would be 13. These calves have clear coats. Animals that look more alike are harder, and then fewer of the similar pictures are
correct. So this step is only a beginning, and the next ones are needed.

This step takes the longest. It needs no names, so it runs only once while the masks are open. When you press **Train and
name** again, PoseR goes on with step 4. After you close napari, everything has to run again.

## 4. Learn the names

<img src="../assets/ui/identity-4-names.png" width="800" alt="The window after the training: eight calves with their names, five of them with a number, and the list of doubtful pieces"><br>
*After the training. Two pieces of every calf had been named before. The five names with a number were found by PoseR, the three without one are from these examples. A dot marks the head. For Black it is on the wrong side. PoseR 0.0.1b8.dev*

Now the network has a first idea of what makes the animals different, but it does not know their names yet. It learns them from
your examples. Two things help when there are only a few: it goes on seeing the pairs of step 3, which need no names, and it is
held close to what it learned before. It does this three times and takes the average.

The result is a chance for every name in every picture.

## 5. Join the pieces to paths

<img src="../assets/ui/identity-5-paths.png" width="800" alt="Left, a calf stands at the wall and is seen from the side. Its name is Star 0.09, and another calf has the name Stripes 0.98. Right, the first calf has walked away from the wall, is seen from above, and its name is Star 0.98"><br>
*Left: by its looks alone, the calf at the wall would be Stripes. But Stripes is in the same picture, so PoseR calls it Star, with a low number. Right: the same calf eight seconds later. Now its looks say Star, too. PoseR 0.0.1b8.dev*

Looks alone are sometimes wrong, for example when an animal is half hidden or is seen from an unusual side. So PoseR looks at the
whole video at once and searches for the best paths, one for every animal. You do not see this search, only the names that come
out of it.

In this training, the network alone gives the correct name to 96 of 100 pictures that nobody had named. After this step it is more
than 99.

The paths can be wrong, too. In the first six seconds of this video, PoseR exchanged the names of Star and Stripes. One of these
pieces is in the list of step 4: Star 0.67, frames 0 to 96.

Some rules are strict:

- A piece has one name.
- An animal is never in two places at the same time.
- The names that you gave stay.

Everything else has a price. A name that does not fit the looks is expensive. A path that goes on where the last piece ended is
cheap. If you have drawn nests, an animal should come out of the nest that it went into, and another one costs something. From all
possible combinations, PoseR takes the cheapest one.

## What the number beside a name means

It is the average chance that the network gave to this name in the pictures of the piece. A low number has one of
two reasons: the network was not sure who it is, or the path chose another name than the looks. Both are worth a look. The
number is not the chance that the name is correct. In the picture of step 5, Star has only 0.09 on the left, and this name
is correct.

A name without a number is one that you gave.

After a training, the list shows the pieces in which PoseR expects at least one wrong picture. The more it expects, the higher
a piece stands. So a long piece with some doubt comes before a short piece with much doubt. In the picture of
step 4, Rear with 0.95 and 200 pictures stands above Black with 0.35 and 9 pictures.

A piece of a single picture that has a name is never in the list, however low its number is. So a wrong name can stay there
unnoticed, for example while two animals touch.

## How well does it work?

Nothing in the method is made for one kind of animal. To check this, it was tried on public recordings of different animals, with
the same settings for all. A script played the person: it named ten pieces of every animal, from the top of the list, and never made
a mistake. Then PoseR named the other pieces.

| Recording | Can you tell the animals apart? | Correct names, of 100 that PoseR gave | By chance |
|-|-|-|-|
| [8 calves](https://huggingface.co/datasets/tonyFang04/8-calves), 12 minutes | Yes, every coat is different | 97 | 13 |
| The same calves, the whole hour | Yes | 99.9 | 13 |
| [6 pigs](https://zenodo.org/records/18155637), 5 minutes | With effort: all are white, some have grey spots | 100 | 17 |
| [3 black mice](https://zenodo.org/records/14580256), 7 minutes | No, they have no marks | 91 | 33 |
| [7 black mice](https://zenodo.org/records/14580256), 7 minutes | No, they have no marks | 44 | 14 |

- **Clear marks help most.** With only two named pieces of every calf, more than 99 of 100 names were correct. (With ten, only the
  short and difficult pieces are left for PoseR. So the share looks lower, although the same names are wrong.) After ten pieces and 14
  checked ones, no wrong name was left in the whole recording.
- **An hour takes hardly longer than a few minutes.** For the whole hour of the calves, with 67,242 outlines, the training took 11
  minutes on a Mac with an M4 Pro chip. For the first 12 minutes it took 8. (The one in the film took 13, because another
  calculation used the graphics processor at the same time.)
- **Animals that are always in sight are easier.** In the pen of the pigs, all six can be seen all the time. So where five have
  their names, only one name is left for the sixth. The looks alone gave 83 correct names of 100, the paths did the rest.
- **Without any mark, the looks hardly help.** For the seven black mice, the network alone gave 23 correct names of 100. By chance it
  would be 14. The result also changes from training to training: the three mice got 84 in another one. If you cannot tell your
  animals apart, PoseR cannot either.

A person makes mistakes, so expect a little less. And these are four recordings, not a hundred: check the names in your own.

<details>
<summary>Where the recordings and outlines come from</summary>

All three datasets are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- The calves are from 8-Calves (Fang, Hannuna and Campbell). It has a box and a name for every calf in every frame. The outlines
  were made from the boxes with SAM 2.
- The pigs are from PigTracking (University of the West of England), the recording G3_15AUG24 with two pictures per second. The
  outlines and the names are part of the dataset.
- The mice are from the UDMT dataset. The outlines are simply the dark parts of each picture. The truth is known for every 300th
  frame, so only these frames were counted.

</details>

## What it cannot do

- It needs outlines. Without masks there is nothing to follow.
- It needs a difference that you can see. If you cannot tell your animals apart, you can neither name examples nor check the
  names.
- It does not see colours. A red mark and a green one can look the same to it.
- It sees small pictures. A body of the usual length is 38 dots long, so a mark that is much smaller than an ear gets lost.
- It learns every recording anew. What it learned in one video does not help in the next one.

The code is in `src/poser/core/identity/`, with files for every step: `pieces.py`, `pictures.py` and `heading.py`,
`fingerprints.py`, `naming.py`, `paths.py`. The main numbers of the method are in `IdentityConfig` in
`src/poser/core/schemas/identity.py`.

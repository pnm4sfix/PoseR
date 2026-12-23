# How PoseR tells animals apart

This page is for everyone who uses the [Identity panel](../guides/name-animals.md) and wants to know what happens after
**Train and name**. You need no mathematics.

![PoseR follows a mouse, cuts all mice out of the video, learns their looks and names, and names every mouse](../assets/demos/how-animals-are-told-apart.gif)
*The five steps. The training is real, its eleven minutes are shortened. PoseR does not show the cut-outs of step 2, they were opened in napari for this film. The mice are drawn. PoseR 0.0.1b8.dev*

Five steps, one after the other:

1. PoseR **follows** every animal for as long as there is no doubt.
2. It **cuts out** every animal and turns it, so that its head points to the right.
3. It **learns the looks**: which pictures show the same animal. It needs no names for that.
4. It **learns the names** from your examples.
5. It **joins** everything to one path for every animal.

The first step happens when you open the outlines, the others after **Train and name**.

## 1. Follow, and stop when in doubt

<img src="../assets/ui/identity-1-pieces.png" width="800" alt="Two mice before they touch, while they touch and afterwards. Only before, one of them has a white line"><br>
*The white line marks the piece that was chosen. It ends when the two animals touch. PoseR 0.0.1b8.dev*

PoseR compares every mask image with the next one and links each outline to the closest one. It stops when it cannot be sure:

- **Two animals touch.** Afterwards nobody can say from the outlines alone who is who.
- **An animal hides**, or no outline is close enough. From one mask image to the next, an animal is allowed to move 0.8 body
  lengths.
- **Two outlines are almost equally close.** The second one must be more than 1.5 times as far away as the closest one.

A stretch without doubt is a **piece**. PoseR prefers many short pieces to a few long ones, because you name a piece as a
whole. So a piece must never hold two animals. The recording in the pictures lasts 3 minutes and has 320 pieces.

## 2. Cut out, with the head to the right

<img src="../assets/ui/identity-2-pictures.png" width="800" alt="On the left the video with four mice that look in four directions. On the right the same mice cut out, all with the head to the right"><br>
*Left: the video. Right: what PoseR cut out of this frame. The colours show which cut-out belongs to which mouse. PoseR 0.0.1b8.dev*

The network should look at the animal, and not at where it is or which way it runs. So PoseR turns every animal along its
body, brings all pictures of a recording to the same scale, and compares the brightness with the average of the animal's own
fur. A large animal stays larger than a small one. Everything outside the outline is removed.

An outline does not say which end is the head. PoseR finds out by itself: animals usually run head first. A small network
learns from the running animals what a head looks like, and then judges the ones that rest. The pictures of a piece help each
other. Where some doubt remains, PoseR looks at the picture both ways round when it names the animal.

PoseR never mirrors a picture. A mark on the left side would become a mark on the right side, and that can be another animal.

## 3. Learn the looks, without names

The network needs to know how many animals there are, but not who is who. The video itself is the teacher:

- Two pictures **from one piece** show the same animal.
- Two animals **in one moment** are different ones.

The network gets thousands of such pairs and learns to describe every picture with a list of 128 numbers, its **fingerprint**.
Pictures of one animal get similar fingerprints. PoseR does not show them either, only a bar that says how far it is.

Does this work without a single name? For this page, the network looked at every picture and searched for the most similar
pictures from six other pieces. In this recording, 99 of 100 of them show the same animal. By chance it would be 24. But the
drawn mice are easy to tell apart. Real animals look more alike, and then fewer of the similar pictures are correct. So this
step is only a beginning, and the next ones are needed.

This step takes the longest. It needs no names, so it runs only once while the masks are open. When you press **Train and
name** again, PoseR goes on with step 4. After you close napari, everything has to run again.

## 4. Learn the names

<img src="../assets/ui/identity-4-names.png" width="800" alt="The window after the training: four mice with names and numbers, and the list with three pieces"><br>
*After the training. PoseR has found these four names from two named pieces of every animal. PoseR 0.0.1b8.dev*

Now the network has a first idea of what makes the animals different, but it does not know their names yet. It learns them from
your examples. Two things help when there are only a few: it goes on seeing the pairs of step 3, which need no names, and it is
held close to what it learned before. It does this three times and takes the average.

The result is a chance for every name in every picture.

## 5. Join the pieces to paths

<img src="../assets/ui/identity-5-paths.png" width="800" alt="The mouse called Patch goes into the nest, is hidden, and comes out again with the same name"><br>
*Patch goes into the nest and comes out 13 seconds later. These are two pieces, and PoseR found the correct name for both. PoseR 0.0.1b8.dev*

Looks alone are sometimes wrong, for example when an animal is half hidden. So PoseR looks at the whole video at once and
searches for the best paths, one for every animal. You do not see this search, only the names that come out of it.

Some rules are strict:

- A piece has one name.
- An animal is never in two places at the same time.
- The names that you gave stay.

Everything else has a price. A name that does not fit the looks is expensive. A path that goes on where the last piece ended is
cheap. Coming out of another nest than the one it went into costs something. From all possible combinations, PoseR takes the
cheapest one.

## What the number beside a name means

It is the average chance that the network gave to this name in the pictures of the piece. A low number has one of
two reasons: the network was not sure who it is, or the path chose another name than the looks. Both are worth a look. The
number is not the chance that the name is correct.

A name without a number is one that you gave.

After a training, the list shows the pieces in which PoseR expects at least one wrong picture. The more it expects, the higher
a piece stands. So a long piece with some doubt comes before a short piece with much doubt. The three pieces in the picture of
step 4 have 0.97. They are in the list because they are long: a little doubt in every picture adds up.

A piece of a single picture is never in the list, however low its number is. So a wrong name can stay there unnoticed, for
example while two animals touch.

## What it cannot do

- It needs outlines. Without masks there is nothing to follow.
- It needs a difference that you can see. If you cannot tell your animals apart, you can neither name examples nor check the
  names.
- It sees small pictures. A body of the usual length is 38 dots long, so a mark that is much smaller than an ear gets lost.
- It learns every recording anew. What it learned in one video does not help in the next one.

The code is in `src/poser/core/identity/`, with files for every step: `pieces.py`, `pictures.py` and `heading.py`,
`fingerprints.py`, `naming.py`, `paths.py`. The main numbers of the method are in `IdentityConfig` in
`src/poser/core/schemas/identity.py`.

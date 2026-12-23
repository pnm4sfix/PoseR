# How well does PoseR work?

This page is for everyone who wants to know how far to trust PoseR. It holds the numbers that were measured with public
recordings and PoseR 0.0.1b8.dev. The first part is about behaviours, the second about the names of animals.

A number alone says little. Compare it with **By chance**: this is the result of somebody who only guesses.

## Behaviours

A person had said which behaviour is in each bout or clip. Then a published decoder gave its answer, and the two were compared.
All scores go from 0 to 1, and 1 is best. [What the numbers mean](../guides/check-a-decoder.md#what-the-numbers-mean) explains each
of them.

| Test | Decoder | What was compared |
|-|-|-|
| Zebrafish recording | `zeblr.ckpt` | 61 bouts of the test recording from the [quick start](../tutorials/quickstart.md) |
| Zebrafish clips | `zeblr.ckpt` | 177 clips, the test set `ZebLR` |
| Mouse clips | `oftfull.ckpt` | 255 clips of mice in an open field, the test set `OFT/full` |

You can [repeat the tests with the clips](../guides/reproduce-the-paper.md) yourself. For the other published decoders there are
no numbers here. That guide says what is in the way for some of them.

### How often is the decoder correct?

**Accuracy** is the share of correct answers. Compare it with a decoder that always gives the most frequent answer: it has learned
nothing, and can still look good.

<!-- figure: bars -->

| Test | Accuracy | Always the most frequent answer | By chance |
|-|-|-|-|
| Zebrafish recording | 0.951 | 0.918 | 0.333 |
| Zebrafish clips | 0.904 | 0.650 | 0.333 |
| Mouse clips | 0.839 | 0.612 | 0.333 |

In the zebrafish recording, 56 of the 61 bouts are turns to the right. So the accuracy alone says little there. The **balanced
accuracy** counts every behaviour equally, also a rare one:

<!-- figure: bars -->

| Test | Balanced accuracy | Always the most frequent answer | By chance |
|-|-|-|-|
| Zebrafish recording | 0.973 | 0.500 | 0.333 |
| Zebrafish clips | 0.906 | 0.333 | 0.333 |
| Mouse clips | 0.833 | 0.333 | 0.333 |

Here, all three tests are far above both. The recording has no turn to the left, so only two behaviours count there.

### Zebrafish recording

Each row is what the person said, each column is the answer of the decoder. The only mistakes are three turns to the right that were
called forward.

<!-- figure: matrix -->

| Bouts of | called forward | called left | called right |
|-|-|-|-|
| forward | 5 | 0 | 0 |
| left | 0 | 0 | 0 |
| right | 3 | 0 | 53 |

| Behaviour | Precision | Recall | F1 | Bouts |
|-|-|-|-|-|
| forward | 0.625 | 1.000 | 0.769 | 5 |
| left | | | | 0 |
| right | 1.000 | 0.946 | 0.972 | 56 |

There are only 5 bouts of forward, so its numbers are uncertain.

### Zebrafish clips

The most frequent mistake is the same: a turn to the right that is called forward.

<!-- figure: matrix -->

| Clips of | called forward | called left | called right |
|-|-|-|-|
| forward | 50 | 1 | 2 |
| left | 1 | 8 | 0 |
| right | 13 | 0 | 102 |

| Behaviour | Precision | Recall | F1 | Clips |
|-|-|-|-|-|
| forward | 0.781 | 0.943 | 0.855 | 53 |
| left | 0.889 | 0.889 | 0.889 | 9 |
| right | 0.981 | 0.887 | 0.932 | 115 |

There are only 9 clips of left, so its numbers are uncertain.

### Mouse clips

The names of the behaviours come from the test set, which does not explain them. Most mistakes are between supported and
unsupported, or are called grooming.

<!-- figure: matrix -->

| Clips of | called supported | called unsupported | called grooming |
|-|-|-|-|
| supported | 139 | 10 | 7 |
| unsupported | 10 | 69 | 13 |
| grooming | 0 | 1 | 6 |

| Behaviour | Precision | Recall | F1 | Clips |
|-|-|-|-|-|
| supported | 0.933 | 0.891 | 0.911 | 156 |
| unsupported | 0.863 | 0.750 | 0.802 | 92 |
| grooming | 0.231 | 0.857 | 0.364 | 7 |

It found 6 of the 7 clips of grooming, but it also called 20 other clips grooming. So most of its answers "grooming" are wrong. And 7
clips are too few to say how good it is at grooming.

## Names of animals

Nothing in [the method](identity.md) is made for one kind of animal. To check this, it was tried on four public recordings, with the
same settings for all. A script played the person. It named ten pieces of every animal, from the top of the list, as the
[guide](../guides/name-animals.md) says. Then PoseR named the other pieces, and its names were compared with the truth.

**The script never makes a mistake. A person does, so expect a little less.**

### The recordings

The calves were tested three times: the first 12 minutes, 12 minutes from later in the video, and the whole recording.

| Recording | Length | Pictures | Outlines | Can you tell the animals apart? |
|-|-|-|-|-|
| 8 calves, first 12 minutes | 12 minutes | 14,397 | Made with SAM 2 | Yes, every coat is different |
| 8 calves, from minute 20 | 12 minutes | 14,339 | Made with SAM 2 | Yes, the same calves |
| 8 calves, whole recording | 56 minutes | 67,242 | Made with SAM 2 | Yes, the same calves |
| 6 pigs | 5 minutes | 3,600 | Part of the dataset | With effort: all are white, some have grey spots |
| 3 black mice | 7 minutes | 3,359 | The dark parts of the picture | No, they have no marks |
| 7 black mice | 7 minutes | 8,274 | The dark parts of the picture | No, they have no marks |

A **picture** is one outline of one animal. For the black mice, the truth is known only for every 300th frame of the video. So only
these frames could be counted: 282 pictures of the three mice, and 689 of the seven.

<details>
<summary>Where the recordings and outlines come from</summary>

All three datasets are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- The calves are from [8-Calves](https://huggingface.co/datasets/tonyFang04/8-calves) (Fang, Hannuna and Campbell). It has a box
  and a name for every calf in every frame. The outlines were made from the boxes with SAM 2.
- The pigs are from [PigTracking](https://zenodo.org/records/18155637) (University of the West of England), the recording
  G3_15AUG24 with two pictures per second. The outlines and the names are part of the dataset.
- The mice are from the [UDMT dataset](https://zenodo.org/records/14580256). The outlines are only the dark parts of each picture.

</details>

### How many names are correct?

Of 100 pictures that nobody had named, this many got the correct name. **By looks alone** is what the network says before PoseR
[joins the pieces to paths](identity.md#5-join-the-pieces-to-paths).

<!-- figure: bars -->

| Recording | Correct names | By looks alone | By chance |
|-|-|-|-|
| 8 calves, first 12 minutes | 97 | 96 | 13 |
| 8 calves, from minute 20 | 99.6 | 98 | 13 |
| 8 calves, whole recording | 99.9 | 97 | 13 |
| 6 pigs | 100 | 86 | 17 |
| 3 black mice | 91 | 56 | 33 |
| 7 black mice | 44 | 23 | 14 |

- **Clear marks help most.** Every calf has a coat of its own, and the looks alone are nearly enough.
- **Animals that are always in sight are easier.** In the pen of the pigs, all six can be seen all the time. So where five have their
  names, only one name is left for the sixth. The paths corrected all mistakes of the looks.
- **Without any mark, the looks help little.** For the seven black mice, more than half of the names are wrong. The three black mice
  got better names, mostly because of the paths. If you cannot tell your animals apart, do not rely on the names.

The pictures that the script had named are not counted above. With them, the numbers are higher:

| Recording | Named pieces | Pictures in them, of 100 | Correct names of all pictures |
|-|-|-|-|
| 8 calves, first 12 minutes | 80 | 91 | 99.8 |
| 8 calves, from minute 20 | 80 | 68 | 99.9 |
| 8 calves, whole recording | 80 | 47 | 99.9 |
| 6 pigs | 60 | 71 | 100 |
| 3 black mice | 30 | 20 | 93 |
| 7 black mice | 70 | 26 | 58 |

### How many pieces do you have to name?

The script started again with fewer and with more named pieces. Where a number is missing, it was not measured. **Calves** are
the first 12 minutes, **Calves, later** the 12 minutes from minute 20.

<!-- figure: curves -->

| Named pieces of every animal | Calves | Calves, later | 6 pigs | 3 black mice | 7 black mice |
|-|-|-|-|-|-|
| 1 | 94 | 99.9 | 65 | 41 | |
| 2 | 99.6 | 99.8 | 84 | | |
| 3 | 99.4 | 99.8 | 88 | 64 | |
| 5 | 99.1 | 99.8 | 91 | 75 | |
| 10 | 97 | 99.6 | 100 | 91 | 44 |
| 20 | | | | 82 | 58 |

For the calves, two pieces of each were enough, and from minute 20 even one. The pigs needed ten. With one and with five pieces of
each of the seven black mice, PoseR stopped, because it could not work out the paths in time. It then asks for more names.

Why do the calves have fewer correct names with ten pieces than with two? The same names are wrong, but only the short, difficult
pieces are left to count.

<details>
<summary>The same with all pictures, also those that the script had named</summary>

| Named pieces of every animal, all pictures counted | Calves | Calves, later | 6 pigs | 3 black mice | 7 black mice |
|-|-|-|-|-|-|
| 1 | 96 | 99.9 | 71 | 43 | |
| 2 | 99.8 | 99.9 | 89 | | |
| 3 | 99.8 | 99.9 | 92 | 67 | |
| 5 | 99.8 | 99.9 | 96 | 78 | |
| 10 | 99.8 | 99.9 | 100 | 93 | 58 |
| 20 | | | | 87 | 74 |

</details>

### Does it help to check the doubtful names?

After the training, PoseR lists the names that it doubts. The script checked up to 29 of them, corrected the wrong ones, and PoseR
trained again. All pictures are counted here, so that the numbers before and after can be compared.

| Recording | Checked names | Wrong among them | Correct before | Correct after | Wrong pieces before | Wrong pieces after |
|-|-|-|-|-|-|-|
| 8 calves, first 12 minutes | 14 | 3 | 99.8 | 100 | 5 | 0 |
| 8 calves, from minute 20 | 29 | 0 | 99.9 | 99.9 | 9 | 9 |
| 6 pigs | 29 | 0 | 100 | 100 | 0 | 0 |
| 3 black mice | 28 | 2 | 93 | 90 | 19 | 26 |
| 7 black mice | 28 | 12 | 58 | 67 | 272 | 221 |

In the first 12 minutes of the calves, no wrong name was left. The checks do not always help. In the 12 minutes from minute 20,
all checked names were correct, and the 9 wrong pieces were not among them. For the three black mice, the second training had
fewer correct names than the first. For the black mice, only the pieces with a known answer are counted as wrong.

### Does the number beside a name help?

If you keep only names with [a number](identity.md#what-the-number-beside-a-name-means) of 0.5 or more, this is left:

| Recording | Names with 0.5 or more, of 100 | Correct among these | Correct among all |
|-|-|-|-|
| 8 calves, first 12 minutes | 97 | 98 | 97 |
| 8 calves, from minute 20 | 98 | 99.8 | 99.6 |
| 8 calves, whole recording | 96 | 99.9 | 99.9 |
| 6 pigs | 82 | 100 | 100 |
| 3 black mice | 28 | 92 | 91 |
| 7 black mice | 10 | 55 | 44 |

A high number is no proof. For the seven black mice, nearly half of the names with 0.5 or more are wrong.

### How far did each animal go?

With a wrong name, the distance that an animal went is wrong, too. Here the distance that each animal went by PoseR's names is
compared with the distance by the true names. The outlines are the same for both, so this shows only the mistakes that come from
wrong names. For the black mice, the true distance is not known.

| Recording | Animals with a wrong distance | Largest error |
|-|-|-|
| 8 calves, first 12 minutes | 2 | 2.7% |
| 8 calves, from minute 20 | 6 | 1.5% |
| 8 calves, whole recording | 8 | 0.9% |
| 6 pigs | 0 | 0% |

The numbers for each animal, with ten named pieces of each. Correct names are of 100 pictures that nobody had named, and rounded.
The calves are [named after their coats](../guides/name-animals.md).

<details>
<summary>The calves, first 12 minutes</summary>

| Calf, first 12 minutes | Correct names | Body lengths by PoseR's names | Body lengths by the true names |
|-|-|-|-|
| Belt | 100 | 39.6 | 39.6 |
| Ring | 100 | 32.3 | 32.3 |
| Spots | 100 | 45.5 | 45.5 |
| Star | 86 | 33.8 | 32.9 |
| Rear | 100 | 24.0 | 24.0 |
| Patches | 100 | 33.1 | 33.1 |
| Stripes | 83 | 33.3 | 33.6 |
| Black | 100 | 40.2 | 40.2 |

</details>

<details>
<summary>The calves, from minute 20</summary>

| Calf, from minute 20 | Correct names | Body lengths by PoseR's names | Body lengths by the true names |
|-|-|-|-|
| Belt | 100 | 52.3 | 52.3 |
| Ring | 100 | 58.9 | 58.9 |
| Spots | 99.8 | 60.6 | 59.8 |
| Star | 99.8 | 46.4 | 46.8 |
| Rear | 99 | 51.2 | 51.1 |
| Patches | 99.8 | 55.5 | 56.0 |
| Stripes | 100 | 55.6 | 55.3 |
| Black | 99.1 | 57.0 | 57.0 |

</details>

<details>
<summary>The calves, whole recording</summary>

| Calf, whole recording | Correct names | Body lengths by PoseR's names | Body lengths by the true names |
|-|-|-|-|
| Belt | 100 | 174.0 | 174.7 |
| Ring | 99.9 | 188.1 | 187.4 |
| Spots | 99.9 | 293.2 | 291.2 |
| Star | 99.9 | 243.2 | 245.4 |
| Rear | 99.7 | 219.4 | 219.4 |
| Patches | 99.9 | 225.5 | 226.0 |
| Stripes | 99.9 | 201.6 | 201.9 |
| Black | 99.8 | 203.0 | 202.9 |

</details>

<details>
<summary>The pigs</summary>

| Pig | Correct names | Body lengths by PoseR's names | Body lengths by the true names |
|-|-|-|-|
| Pig 1 | 100 | 23.4 | 23.4 |
| Pig 2 | 100 | 16.5 | 16.5 |
| Pig 3 | 100 | 16.8 | 16.8 |
| Pig 4 | 100 | 27.2 | 27.2 |
| Pig 5 | 100 | 22.4 | 22.4 |
| Pig 6 | 100 | 19.6 | 19.6 |

</details>

<details>
<summary>The black mice</summary>

| Mouse, group of three | Correct names |
|-|-|
| Mouse 1 | 89 |
| Mouse 2 | 96 |
| Mouse 3 | 90 |

| Mouse, group of seven | Correct names |
|-|-|
| Mouse 1 | 43 |
| Mouse 2 | 50 |
| Mouse 3 | 43 |
| Mouse 4 | 34 |
| Mouse 5 | 55 |
| Mouse 6 | 51 |
| Mouse 7 | 33 |

</details>

### Does a piece ever hold two animals?

It should not, because you name a piece as a whole. It happens, but rarely:

| Recording | Pieces | With a single picture | Pictures in a piece of another animal |
|-|-|-|-|
| 8 calves, first 12 minutes | 310 | 141 | 0 of 14,397 |
| 8 calves, from minute 20 | 1,201 | 589 | 1 of 14,339 |
| 8 calves, whole recording | 3,251 | 1,754 | 3 of 67,242 |
| 6 pigs | 374 | 171 | 0 of 3,600 |
| 3 black mice | 1,027 | 548 | 2 of 282 |
| 7 black mice | 2,300 | 1,323 | 2 of 689 |

### How long does the training take?

These times were measured on a Mac with an M4 Pro chip. An empty cell was not measured.

| Recording | Pictures | First training, minutes | After the checks, minutes |
|-|-|-|-|
| 8 calves, first 12 minutes | 14,397 | 9 | 3 |
| 8 calves, from minute 20 | 14,339 | 9 | 3 |
| 8 calves, whole recording | 67,242 | 11 | |
| 6 pigs | 3,600 | 5 | 2 |
| 3 black mice | 3,359 | 6 | 2 |
| 7 black mice | 8,274 | 10 | 4 |

The whole recording of the calves has nearly five times as many pictures as its first 12 minutes, but the training takes only a
little longer. Other work on the same computer makes it slower: the training in [the film of the
guide](../guides/name-animals.md#3-let-poser-name-the-others) took 13 minutes for the first 12 minutes of the calves.

### What these numbers do not say

- Four recordings are few. Check the names in your own.
- The pigs are not all the same: some have grey spots. How well PoseR names pigs without spots was not tested.
- Without marks, the result changes from training to training. In another training, with an earlier version, the three black mice had
  84 correct names of 100.
- For the black mice, few pictures have a known answer, so their numbers are uncertain.
- How well PoseR works with poor outlines was not measured.

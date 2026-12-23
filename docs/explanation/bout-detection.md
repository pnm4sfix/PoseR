# How PoseR finds bouts

This page is for everyone who [finds bouts](../guides/extract-bouts.md) and wants to know what the settings do. You need no
mathematics.

![Finding bouts in the test recording with the thresholds 2, 10 and 20](../assets/demos/how-bouts-are-found.gif)
*Finding bouts with three thresholds. The fish is slowed down. PoseR 0.0.1b8.dev*

The film shows the upper part of the window with the test recording of the [quick start](../tutorials/quickstart.md): a zebrafish
larva with 19 body points. The **Analysis** panel with the settings was moved to the left side of the window. The
**Annotation** panel on the right lists the bouts.

1. The fish rests. Then its tail beats: this is a bout.
2. PoseR finds the bouts with threshold 2. Bout 30 is a weak one: only the end of the tail moves.
3. With threshold 10, [fewer bouts](#hills-that-stand-out) are left. The weak one, in the frames 12,951 to 13,053, is no
   longer in the list. With threshold 20, only a few bouts are left.
4. All of these are strong. This is one of them: the tail beats, and the whole body turns.

The idea: PoseR describes the movement of the body with one number for every frame. One after the other, these numbers make a
curve. While the animal rests, the curve is low. When something happens, it goes up and down again, like a hill. Every hill
that stands out far enough is a **bout**. You do not see this curve in the program, only the bouts that come out of it.

## The curve

For every frame, PoseR asks how much the body points move compared with one point in the middle of the animal, the **Center
node index**. So it sees the movements *of the body*, such as the beat of a tail or a turn. The way of the whole animal from
one place to another does not count.

The two methods look at the movement in different ways:

| Method | What makes a hill |
|-|-|
| **orthogonal** | Body points that move sideways, away from the direction of their last step. The points of a beating tail move along curves and do this all the time. Movement straight on, or straight back, counts little. |
| **egocentric** | Body points that move a lot, in any direction. |

Every body point has its own value. PoseR takes the middle one of all values, the median. So one badly found point does not
matter, unless it is the centre. And a movement of only a few points makes a low hill. That is why one movement in the film is
weak: only the end of the tail takes part.

## Smoothing

This curve still trembles, because poses are never perfect and because a tail beats several times in one bout. PoseR smooths
it: every value becomes an average of the values around it, mostly of those within a tenth of a second. The trembling
shrinks, and the beats of one bout grow together into one hill.

For this, PoseR must know how many frames a tenth of a second has. That is why **FPS** must be correct. The test recording has
330 frames per second. With 25, the number at which the panel starts, PoseR finds 323 bouts in it instead of 83: short pieces
of movements, and moments of rest in which the points only tremble.

## Hills that stand out

A hill counts when it stands out from its surroundings. How far is far enough? PoseR first measures how much the curve usually
goes up and down in this recording. With threshold 2, a hill must rise above its foot by at least twice this amount, with threshold
10 by ten times this amount. So the **Threshold** says how strong a movement must be:

<img src="../assets/ui/threshold.png" width="800" alt="Three bouts of the zebrafish larva in five pictures each: only the end of the tail moves, the tail beats and rests again, the tail beats while the whole body turns"><br>
*Three bouts, and the highest threshold that still finds each of them. In every row the pictures are 13 frames apart. PoseR 0.0.1b8.dev*

In the first row, only the end of the tail waves. In the second, the whole tail beats for a moment, and the fish turns by almost
50 degrees. In the third, the tail beats on and on, and the fish turns by almost 80. To see them move, find the bouts of the
test recording with threshold 2. In the list, they are the bouts 30, 7 and 14.

<!-- figure: bouts -->

A higher threshold finds fewer bouts. This is how many PoseR finds in the whole test recording, with **FPS** 330 and **Center
node index** 13 as in the quick start:

| Threshold | 2 | 5 | 10 | 15 | 20 | 30 |
|-|-|-|-|-|-|-|
| Bouts | 83 | 80 | 60 | 23 | 7 | 1 |

These numbers are for **orthogonal**. The two methods measure in different units, so their thresholds cannot be compared. The
same threshold can also mean another strength in another recording, because PoseR measures every curve anew.

A bout begins and ends on the two sides of its hill, a little below the middle of the height. There, the hill must be at least 5
frames wide. Smoothing makes a hill wider than the movement. So a bout begins a little before the movement and ends a little
after it. With **egocentric**, PoseR adds 20 more frames on both sides. If the tops of two hills are less than half a second
apart, only the higher one counts.

At the end, the **Analysis** panel leaves out bouts that are shorter than **Min frames** or longer than **Max frames**. Commands
and Python keep them.

## What this means for your settings

- **FPS**: always the real frame rate of the video.
- **Center node index**: a body point in the middle of the animal that is found well. Body points are counted from 0. All
  others are measured from this one, so if it trembles, the whole body seems to move. Bout 1 of the test recording is such a
  case. In its frames, 145 to 302, the fish rests, but the centre trembles by about one pixel.
- **Threshold**: start with the number that is there, 2 for **orthogonal** and 7 for **egocentric**. If PoseR finds bouts where
  nothing happens, go up. With 5, for example, bout 1 of the test recording is gone. If PoseR misses movements that you see,
  go down.

## When it does not work

- **Behaviours without a clear movement**, such as resting or a slow turn, make no hill that stands out.
  [Mark them by hand](../guides/extract-bouts.md#mark-bouts-by-hand).
- **Missing body points** are counted as if they were in the corner of the picture. So an animal that disappears seems to
  jump, and a jump can become a bout. The same happens when only the centre is missing. Look at the bouts around such gaps.

The code is in `src/poser/core/bout_detection.py`. Its functions also return the smoothed curve, if you want to look at it.

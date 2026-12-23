# Skeletons

This page is for people who train a decoder: it lists the skeletons that PoseR knows and shows how to write one for
your own animal.

A **skeleton** is the list of body points of an animal and the connections between them. The network uses the connections to know
which points belong together. Two of the points have a special role:

- All points are measured from the **centre**, so that it does not matter where the animal is.
- The animal is turned until its **head** points up, so that it does not matter which way it faces.

## Built-in skeletons

The order of the body points matters. It has to be the same as in your pose files. The first point has the number 0.

| Name | Points | Centre | Head | Body points, in this order |
|-|-|-|-|-|
| `coco` | 17 | 0 (nose) | 0 (nose) | nose, l_eye, r_eye, l_ear, r_ear, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist, l_hip, r_hip, l_knee, r_knee, l_ankle, r_ankle |
| `drosophila` | 12 | 8 (thorax_rear) | 0 (head) | head, l_foreleg, r_foreleg, abdomen, l_hindleg, r_hindleg, thorax_front, thorax_mid, thorax_rear, l_midleg, r_midleg, abdomen_tip |
| `mouse1` | 13 | 5 (body_centre) | 0 (nose) | nose, head_centre, neck, ear_l, ear_r, body_centre, hip_l, hip_r, tail_base, tail_mid, tail_centre, tail_end, tail_tip |
| `mouse2` | 18 | 10 (r_hindleg) | 0 (nose) | nose, l_ear, r_ear, l_foreleg, r_foreleg, neck, l_forefoot, r_forefoot, body_front, l_hindleg, r_hindleg, l_hip, r_hip, l_hindfoot, r_hindfoot, body_rear, tail_base, tail_tip |
| `ntu_rgbd` | 25 | 20 (spine_shoulder) | 3 (head) | base_of_spine, mid_spine, neck, head, l_shoulder, l_elbow, l_wrist, l_hand, r_shoulder, r_elbow, r_wrist, r_hand, l_hip, l_knee, l_ankle, l_foot, r_hip, r_knee, r_ankle, r_foot, spine_shoulder, l_handtip, l_thumbtip, r_handtip, r_thumbtip |
| `openpose` | 18 | 1 (neck) | 0 (nose) | nose, neck, r_shoulder, r_elbow, r_wrist, l_shoulder, l_elbow, l_wrist, r_hip, r_knee, r_ankle, l_hip, l_knee, l_ankle, r_eye, l_eye, r_ear, l_ear |
| `zeb60fps` | 23 | 0 | 0 | node_0 to node_22 |
| `zebrafish` | 9 | 5 (body_mid) | 0 (left_eye) | left_eye, right_eye, head, body_front, swim_bladder, body_mid, body_rear, tail_mid, tail_tip |
| `zebrafishlarvae` | 19 | 13 (segment_4) | 0 (head_top) | head_top, l_eye, r_eye, mouth, l_otic, yolk, r_otic, heart, body_mid, body_rear, segment_1, segment_2, segment_3, segment_4, segment_5, segment_6, segment_7, segment_8, tail_tip |

`zebrafish` is for adult fish, `zebrafishlarvae` for larvae. The pose model `zeb.pt` finds the points of `zebrafishlarvae`, and the
published decoder for larvae, `zeblr.ckpt`, reads them. But the names of these points in the table are wrong. In the published files,
0 is the nose, 1 to 4 lie around the left eye, 5 to 8 around the right eye, 9 is the hindbrain, 10 to 17 follow the tail, and 18 is
its tip. If you mark larvae yourself, use this order.

The points of `zeb60fps` have no real names. In `coco` and `zeb60fps`, centre and head are the same point, so the animal
cannot be turned. PoseR warns about this at the start of a training. Set `center_node` and `head_node` in
`decoder_config.yml` ([Configuration](configuration.md)) to two different points.

> [!NOTE]
> For `drosophila`, `mouse1`, `mouse2`, `zeb60fps`, `zebrafish` and `zebrafishlarvae`, the network of this version reads every
> number in the list of connections as one lower: a connection from 16 to 17 becomes one from 15 to 16. The number 0 becomes the
> last point. In `zebrafishlarvae`, for example, the tip of the tail is connected to point 0, the nose, and no longer to the point
> before it. Decoders trained with these skeletons, such as the published one for zebrafish larvae, learned these connections and
> work with them. A skeleton that you write yourself is used as you wrote it.

To see the skeletons in the terminal:

```bash
poser skeleton list
poser skeleton info zebrafish
```

## Write your own

You need your own skeleton if your pose files have other body points, or the same ones in another order.

1. Save this text as `my_fish.yaml` in the folder of your `decoder_config.yml`, and change it. A template with an
   explanation of every entry is in [TEMPLATE.yaml](../../src/poser/skeletons/TEMPLATE.yaml).

```yaml
name: my_fish
num_nodes: 7

node_names:
  - eye
  - head
  - pectoral
  - dorsal_fin
  - body_mid
  - peduncle
  - tail_tip

edges:
  - [0, 1]
  - [1, 2]
  - [1, 3]
  - [3, 4]
  - [4, 5]
  - [5, 6]

center_node: 4
head_node: 0
partition_strategy: spatial
```

| Line | Meaning |
|-|-|
| `name` | A name that no built-in skeleton has, and no other file in the folder |
| `num_nodes` | The number of body points |
| `node_names` | Their names, in the order of your pose files. You can leave them out |
| `edges` | The lines: pairs of points that are connected, counted from 0 |
| `center_node`, `head_node` | The numbers of the centre and the head. Without them, both are 0, and the animal is not turned |
| `partition_strategy` | How the network groups neighbouring points: `spatial`, `distance` or `uniform`. Without it, `spatial` |

2. Check it. PoseR finds numbers that do not fit, for example a line to a point that does not exist:

```bash
poser skeleton validate my_fish.yaml
# Valid skeleton: my_fish  (7 nodes)
```

3. Write its name as `layout` into `decoder_config.yml`. PoseR takes the centre and the head from the skeleton, unless
   `center_node` or `head_node` is in the config:

```yaml
model:
  layout: my_fish
  num_nodes: 7
```

4. Train as usual, see [Train a decoder](../guides/train-a-model.md):

```bash
poser train recording_pose.npy --config decoder_config.yml --name my_fish_v1
```

PoseR reads all skeleton files (`*.yaml`, not `*.yml`) next to the config. `poser skeleton list` shows only the built-in
ones and those of installed packages.

## Share a skeleton in a Python package

A package can bring its own skeletons. Write a class:

```python
from poser.skeletons.base import BaseSkeletonSpec


class MyFish(BaseSkeletonSpec):
    name = "my_fish"
    num_nodes = 3
    node_names = ["head", "body", "tail"]
    edges = [[0, 1], [1, 2]]
    center_node = 1
    head_node = 0
```

Then name it in the `setup.cfg` of the package. Here the class is in `my_package/skeletons.py`:

```ini
[options.entry_points]
poser.skeletons =
    my_fish = my_package.skeletons:MyFish
```

After the package is installed, PoseR finds the skeleton by itself.

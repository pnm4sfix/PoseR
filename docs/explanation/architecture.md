# How the code is built

This page is for people who want to change PoseR: it shows which folder does what, how the parts work together, and
where to add something new.

## The layers

The code is in `src/poser`. It is built in layers, and a layer uses the ones below it.

| Layer | Folder or file | What it does | What it uses |
|-|-|-|-|
| What people use | `_panels/` | The panels in napari: buttons, lists and plots | `core/` |
| | `cli/main.py` | The `poser` commands | Every folder below, and `api.py` for `poser predict` |
| | `api.py` | The class `PoseR` for scripts and notebooks | `training/`, `core/`, `skeletons/` |
| Training | `training/` | Prepares the training data, trains decoders, fine-tunes pose models | `core/` |
| The work itself | `core/` | Reads and writes files, finds poses and bouts, decodes behaviours, names animals, keeps the session | `models/`, `skeletons/` |
| The base | `models/` | The networks, and the list of the ones that can be trained | `skeletons/` |
| | `skeletons/` | The body points of each animal and how they are connected | `models/graph.py`, which turns them into a graph for a network |

Of these, only `_panels/` uses napari and Qt, the library that draws the buttons. That is why everything else also works in
the terminal, in a notebook and in a test without a window.

Each command goes to the folder that does its work: `poser train` calls `training/`, and `poser batch` calls `core/`. The
**Train** panel and `PoseR.train()` do not call `training/` themselves. They start `poser train` as a program of its own, so
napari stays usable during a training. `PoseR.train()` waits for the end, unless you give it `blocking=False`.

## What is in `core/`

| File or folder | What it does |
|-|-|
| `io.py`, `video.py` | Read pose files and videos, write pose files |
| `pose_estimation.py` | Finds the poses in a video with a YOLO model |
| `bout_detection.py`, `preprocessing.py` | Find bouts, and turn them into clips |
| `inference.py`, `behaviour_decode.py` | Label every frame, or every bout |
| `batch.py` | Goes through many files |
| `dataset.py`, `augmentation.py` | Give clips to a network, and change them at random during training |
| `training_files.py`, `frame_export.py` | Save labelled bouts and single frames for training |
| `scoring.py`, `metrics.py` | Compare a decoder with labels given by hand |
| `identity/` | Names the animals in a group video |
| `session.py` | The list of recordings, their bouts and labels |
| `settings.py` | Settings of the computer: graphics card, data folder, log |
| `schemas/` | The shapes of data that several files share, also everything in `decoder_config.yml` |
| `exceptions.py` | The errors that PoseR raises on purpose |

## What happens after a click

This is the way from **▶  Predict behaviours (active file)** in the **Inference** panel to the result:

1. `_panels/helpers/decode_page.py` asks the session for the active recording, and asks you where to save.
2. It starts the work in the background, so the window does not freeze.
3. `Inference` in `core/inference.py` reads the poses, prepares one clip per frame and asks the network for a label. The network
   comes from `models/`.
4. `Inference` saves the labels as `.npy` and `.csv`.
5. The page shows the progress. At the end the panel sends the signal `predictions_ready`.
6. The **Ethogram**, **Metrics** and **Annotation** panels receive the labels, if they are open.

The other panels follow the same pattern: a panel reads what you chose, `core/` does the work, and the panel shows the
result.

## How the panels work together

Two things connect the panels:

- **The session.** `get_session(viewer)` in `core/session.py` returns one `SessionManager` for each napari window. All panels
  of that window share it. It knows the recordings, the active one, the bouts and the behaviours.
- **Signals.** A signal is a message from one panel to others. Panels do not know each other. `_wire_panels` in
  `_panels/_factories.py` connects them each time a panel opens. A panel that opens later gets the labels that are there
  already, but not predictions made before.

| Signal | Sent by | Received by |
|-|-|-|
| `active_entry_changed` | Data | Analysis, Annotation, Ethogram, Metrics, Identity |
| `bouts_changed` | Analysis | Annotation |
| `annotations_changed`, `labels_changed` | Annotation | Ethogram |
| `predictions_ready` | Inference | Ethogram, Metrics, Annotation |

## Where to add something

**A skeleton.** For your own project, a file next to the config is enough, see [Skeletons](../reference/skeletons.md). To add
one to PoseR, put the `.yaml` file into `skeletons/built_in/`. PoseR finds it there by itself.

**A model.** Write a class in `models/`, put `@register_model("my_model")` above it, and import the file in `models/__init__.py`.
Then `architecture: my_model` under `model:` in `decoder_config.yml` selects it for training. [Add a
model](../guides/add-a-model.md) shows the class, and how to do it in a package of your own.
`core/inference.py` decodes with the built-in network only.

**A panel.**

1. Write one widget class in `_panels/<name>_panel.py`. It gets the viewer and the session.
2. Add a function `make_<name>_panel` to `_panels/_factories.py`.
3. Add the function to `napari.yaml`, once under `commands` and once under `widgets`. napari builds its menu from this file.
4. If the panel sends or receives signals, connect them in `_wire_panels`. It looks for the open panels in dictionaries such
   as `_data_cache`, so make one for your panel and fill it in `make_<name>_panel`.
5. Put everything that is not about the window into `core/`.

The tests are in `tests/`, in folders with the same names as in `src/poser`. `tests/e2e/` uses PoseR as a person does.

## How these pages are made

The docs are Markdown files, and GitHub shows them as they are. `docs/index.html` makes one interactive page of the same files.
It reads them while it runs, so nothing is written twice, and nothing has to be built first. To see it on your computer, start
a small web server and open <http://localhost:8000>:

```bash
cd docs
python -m http.server
```

| Part | What it does |
|-|-|
| `site/main.js` | Shows one page at a time and starts everything else |
| `site/pages.js`, `site/markdown.js` | Find the pages, and turn their Markdown into what the browser shows |
| `site/films.js`, `site/pictures.js` | Let a reader stop a GIF, and enlarge a picture |
| `site/search.js`, `site/words.js` | Search all pages, and explain the words from the table in `index.md` |
| `site/figures/` | What readers can try out: one file for each figure |
| `site/data/` | What the figures show. `make_recording.py` writes the part about the test recording |

**A page.** Write the Markdown file into one of the folders that are there, and link to it from `index.md`. The menu is made of
these links. A new folder needs a name in `GROUPS` in `site/pages.js`.

**A figure.** Write `site/figures/<name>.js` with a function `draw(box, signal)` that fills the box, and put
`<!-- figure: <name> -->` on a line of its own into the Markdown. GitHub does not show this comment, so the text around it has
to make sense without the figure. Numbers belong into a table below the comment, where the figure can read them.

`make_reference.py` writes the pages about commands and settings from the code. `tests/test_docs_site.py` checks that pages,
figures and data fit together.

## Older code

`_widget.py`, `_loader.py`, `animation.py` and `models/c3d.py` are from the first version of PoseR. The window in
`_widget.py` is no longer in the napari menu. The files are still there because older scripts import from them, and the
built-in network still uses `_loader.py`, which itself uses `core/augmentation.py`: the one place where a layer uses the
one above it. New code belongs in the folders above.

"""
Session management — track multiple (pose_file, video_file) pairs and their
annotation state so an analyst can work through a queue without having to
reload the plugin between files.

Feature 4 of the redesign: session table / multi-layer annotation management.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from itertools import chain, count
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Viewer-keyed singleton registry
# ---------------------------------------------------------------------------

_SESSION_REGISTRY: Dict[int, "SessionManager"] = {}


def get_session(viewer) -> "SessionManager":
    """Return the shared :class:`SessionManager` for *viewer*.

    Creates one on first call and caches it by ``id(viewer)`` so every panel
    always operates on the same session.
    """
    key = id(viewer)
    log.debug(
        "Session for viewer %s: %s",
        key,
        "reused" if key in _SESSION_REGISTRY else "created",
    )
    if key not in _SESSION_REGISTRY:
        _SESSION_REGISTRY[key] = SessionManager(viewer=viewer)
    return _SESSION_REGISTRY[key]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SessionEntry:
    """Everything associated with one (pose_file, video_file) pair.

    Attributes
    ----------
    pose_path:
        Path to the raw pose estimation file (.h5 / .csv).
    video_path:
        Path to the paired video file.
    status:
        "pending" or "done". The active entry is SessionManager.active, not a status.
    coords_data:
        Decoded pose data dict (populated after loading).
    classification_data:
        Annotation dict (populated during annotation).
    layer_names:
        Names of the napari layers that belong to this entry, set by
        SessionManager.claim_layer_name. Not saved, as they are about one window.
    meta:
        Arbitrary extra metadata (fps, species, etc.).
    """

    pose_path: str = ""
    video_path: str = ""
    status: str = "pending"
    coords_data: Dict = field(default_factory=dict)
    classification_data: Dict = field(default_factory=dict)
    layer_names: List[str] = field(default_factory=list)
    bouts: List = field(default_factory=list)
    meta: Dict = field(default_factory=dict)

    @property
    def stem(self) -> str:
        """Filename stem used for layer naming."""
        if self.pose_path:
            return Path(self.pose_path).stem
        if self.video_path:
            return Path(self.video_path).stem
        return "entry"

    def layer_name(self, kind: str) -> str:
        """Return the napari layer name for this entry and layer kind.

        Entries can have files of the same name, so ask
        SessionManager.claim_layer_name for the name of a real layer.

        A video layer is named after the video, so that its name stays the same when
        a pose file is linked to the entry.

        Parameters
        ----------
        kind:
            "points", "video", or "cam0" and so on for one camera of a zarr video.
        """
        if kind != "points" and self.video_path:
            return f"{Path(self.video_path).stem}_{kind}"
        return f"{self.stem}_{kind}"

    def individual_of(self, bout: dict) -> str | None:
        """Return the name of the bout's animal.

        A bout stored without one, as in older session files, belongs to the first
        animal; that is None while the pose data is not loaded.
        """
        return bout.get("individual") or next(iter(self.coords_data), None)

    def to_dict(self) -> dict:
        """Serialise to a JSON-safe dict (omits large arrays)."""
        bouts = []
        for bout in self.bouts:
            # Only these keys: a manual bout also holds coords and ci arrays.
            kept = {
                key: int(bout[key]) for key in ("start", "end", "label") if key in bout
            }
            for key in ("label_source", "individual"):
                if key in bout:
                    kept[key] = str(bout[key])
            bouts.append(kept)
        return {
            "pose_path": self.pose_path,
            "video_path": self.video_path,
            "status": self.status,
            "bouts": bouts,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SessionEntry":
        return cls(
            pose_path=d["pose_path"],
            video_path=d.get("video_path", ""),
            # Older files also hold "active" and "loaded", which mean not done.
            status="done" if d.get("status") == "done" else "pending",
            bouts=d.get("bouts", []),
            meta=d.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

class SessionManager:
    """Manages a queue of :class:`SessionEntry` objects.

    Provides:
    * Add / remove entries.
    * Activate one entry at a time (hides other entries' napari layers).
    * Persist to / restore from ``session.json`` in the project directory.
    * Hold the behaviour label map (behaviour_labels) that all entries share.

    Parameters
    ----------
    project_dir:
        Directory where ``session.json`` will be written.
    viewer:
        Optional napari :class:`Viewer` reference used for layer visibility.
    """

    _SESSION_FILE = "session.json"

    def __init__(self, project_dir: str = "", viewer=None):
        self.project_dir = project_dir
        self.viewer = viewer
        self.entries: List[SessionEntry] = []
        self._active_idx: Optional[int] = None
        # The file and kind each layer name was given to. Names of removed entries
        # stay, because their layers stay in the viewer.
        self._layer_files: dict[str, tuple[str, str]] = {}
        # Label 0 is also every frame outside a bout, so behaviours start at 1.
        self.behaviour_labels: dict[int, str] = {
            0: "other",
            1: "behaviour_1",
            2: "behaviour_2",
        }

    # ------------------------------------------------------------------
    # Entry management
    # ------------------------------------------------------------------

    def add(self, pose_path: str, video_path: str = "", meta: Optional[Dict] = None) -> SessionEntry:
        """Add a new entry to the session queue."""
        entry = SessionEntry(
            pose_path=str(pose_path) if pose_path else "",
            video_path=str(video_path) if video_path else "",
            meta=meta or {},
        )
        self.entries.append(entry)
        log.info(
            "Added entry %d (%s): pose %s, video %s",
            len(self.entries) - 1,
            entry.stem,
            entry.pose_path or "(none)",
            entry.video_path or "(none)",
        )
        self.save()
        return entry

    def remove(self, idx: int) -> None:
        """Remove entry *idx* from the queue."""
        log.debug(
            "Removing entry %s of %d (active index %s)",
            idx,
            len(self.entries),
            self._active_idx,
        )
        if self._active_idx == idx:
            self._active_idx = None
        elif self._active_idx is not None and 0 <= idx < self._active_idx:
            # Every entry after idx moves down one place.
            self._active_idx -= 1
        removed = self.entries.pop(idx)
        log.info(
            "Removed entry %s (%s); %d left, active index now %s",
            idx,
            removed.stem,
            len(self.entries),
            self._active_idx,
        )
        self.save()

    def add_batch(self, pairs: List[tuple]) -> None:
        """Add multiple ``(pose_path, video_path)`` pairs at once."""
        n_before = len(self.entries)
        for pair in pairs:
            pose = pair[0]
            vid = pair[1] if len(pair) > 1 else ""
            meta = pair[2] if len(pair) > 2 else {}
            self.add(pose, vid, meta)
        log.debug(
            "Batch added %d entries; the session has %d",
            len(self.entries) - n_before,
            len(self.entries),
        )

    def claim_layer_name(self, entry: SessionEntry, kind: str) -> str:
        """Return the name of entry's layer of this kind and add it to layer_names.

        It is entry.layer_name(kind) unless another entry or another file has that
        name. Then the file's folder goes in front, and a number behind if needed.
        A layer that already has a name keeps it.
        """
        file = entry.pose_path if kind == "points" else entry.video_path
        layer = (file, kind)
        for name in entry.layer_names:
            if self._layer_files.get(name) == layer:
                return name
        taken = {name for e in self.entries if e is not entry for name in e.layer_names}
        plain = entry.layer_name(kind)
        longer = f"{Path(file).parent.name}_{plain}"
        numbered = (f"{longer}_{n}" for n in count(2))
        for name in chain((plain, longer), numbered):
            if name not in taken and self._layer_files.get(name, layer) == layer:
                break
        self._layer_files[name] = layer
        entry.layer_names.append(name)
        return name

    # ------------------------------------------------------------------
    # Activation (single-active model)
    # ------------------------------------------------------------------

    @property
    def active_idx(self) -> int | None:
        """The index of the active entry, or None."""
        return self._active_idx

    @property
    def active(self) -> Optional[SessionEntry]:
        """The currently active entry, or None."""
        if self._active_idx is None:
            return None
        return self.entries[self._active_idx]

    def activate(self, idx: int) -> SessionEntry:
        """Set entry *idx* as active.

        If a napari viewer is attached, hides all other entries' layers and
        makes this entry's layers visible.
        """
        log.debug(
            "Activating entry %s of %d (active index was %s)",
            idx,
            len(self.entries),
            self._active_idx,
        )
        if idx < 0 or idx >= len(self.entries):
            raise IndexError(f"No session entry at index {idx}")
        self._active_idx = idx
        entry = self.entries[idx]

        if self.viewer is not None:
            # Collect all layer names belonging to other entries
            other_names: set = set()
            for i, e in enumerate(self.entries):
                if i != idx:
                    other_names.update(e.layer_names)
            active_names = set(entry.layer_names)
            log.debug(
                "Showing layers %s; hiding the %d layer(s) of other entries",
                entry.layer_names,
                len(other_names),
            )

            for layer in self.viewer.layers:
                if layer.name in active_names:
                    layer.visible = True
                elif layer.name in other_names:
                    layer.visible = False

        log.info(
            "Activated entry %s (%s): pose %s, video %s, %d bouts, "
            "coords for %d individual(s)",
            idx,
            entry.stem,
            entry.pose_path or "(none)",
            entry.video_path or "(none)",
            len(entry.bouts),
            len(entry.coords_data),
        )
        self.save()
        return entry

    def mark_done(self, idx: Optional[int] = None) -> None:
        """Mark *idx* (or the active entry) as done."""
        log.debug("Mark done: index %s, active index %s", idx, self._active_idx)
        target = idx if idx is not None else self._active_idx
        if target is not None:
            self.entries[target].status = "done"
            log.info("Marked entry %s (%s) done", target, self.entries[target].stem)
            self.save()
        else:
            log.warning("Mark done: no index given and no active entry; nothing marked")

    # ------------------------------------------------------------------
    # Iteration helpers
    # ------------------------------------------------------------------

    def next_pending(self) -> Optional[int]:
        """Return the index of the next entry not done, or None.

        Looks after the active entry and then from the top, the active entry last.
        """
        start = 0 if self._active_idx is None else self._active_idx + 1
        for i in [*range(start, len(self.entries)), *range(start)]:
            e = self.entries[i]
            if e.status != "done":
                log.debug("Next pending entry: %d (%s, %s)", i, e.stem, e.status)
                return i
        log.debug("No pending entry: all %d entries are done", len(self.entries))
        return None

    def all_done(self) -> bool:
        log.debug(
            "All done check: %d of %d entries done",
            sum(e.status == "done" for e in self.entries),
            len(self.entries),
        )
        return all(e.status == "done" for e in self.entries)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path=None) -> None:
        """Write current session to *path* or ``session.json`` in project_dir."""
        if path is None:
            if not self.project_dir:
                log.debug("Session not autosaved: no project_dir set")
                return
            path = os.path.join(self.project_dir, self._SESSION_FILE)
        data = {
            "entries": [e.to_dict() for e in self.entries],
            "active_idx": self._active_idx,
            "behaviour_labels": {
                str(i): name for i, name in self.behaviour_labels.items()
            },
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        log.info(
            "Saved session to %s: %d entries, active=%s",
            path,
            len(self.entries),
            self._active_idx,
        )
        bouts = [b for e in self.entries for b in e.bouts]
        log.debug(
            "Saved %d bouts (%d labelled) and behaviour labels %s; coords are not "
            "saved",
            len(bouts),
            sum(b.get("label", -1) >= 0 for b in bouts),
            self.behaviour_labels,
        )

    def load(self, path=None) -> None:
        """Restore session from *path* or ``session.json`` in project_dir."""
        if path is None:
            path = os.path.join(self.project_dir, self._SESSION_FILE)
        log.debug(
            "Loading session from %s (replacing %d entries)", path, len(self.entries)
        )
        if not os.path.exists(str(path)):
            log.warning("Session file %s does not exist; nothing loaded", path)
            return
        with open(path) as f:
            data = json.load(f)
        self.entries = [SessionEntry.from_dict(d) for d in data.get("entries", [])]
        self._active_idx = data.get("active_idx")
        names = data.get("behaviour_labels")
        if names is None:
            log.debug(
                "%s has no behaviour labels; keeping %s", path, self.behaviour_labels
            )
        else:
            labels = {int(i): name for i, name in names.items()}
            name_0 = labels.pop(0, "other")
            if name_0 != "other":
                log.warning(
                    "Label 0 is always other; the name %r in %s is not used",
                    name_0,
                    path,
                )
            self.behaviour_labels = {0: "other", **labels}
        log.info(
            "Session restored from %s: %d entries, active=%s",
            path,
            len(self.entries),
            self._active_idx,
        )
        bouts = [b for e in self.entries for b in e.bouts]
        log.debug(
            "Restored %d bouts (%d labelled) and behaviour labels %s; session files "
            "hold no coords",
            len(bouts),
            sum(b.get("label", -1) >= 0 for b in bouts),
            self.behaviour_labels,
        )

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        lines = [f"SessionManager({len(self.entries)} entries):"]
        for i, e in enumerate(self.entries):
            marker = "→" if i == self._active_idx else " "
            lines.append(f"  {marker} [{i}] {e.status:12s} {e.stem}")
        return "\n".join(lines)

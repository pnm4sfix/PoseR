"""Experiment parameters for training and decoding.

A TrainingConfig comes either from a YAML file, via
TrainingConfig.from_yaml("decoder_config.yml"), or from keyword arguments.
Machine-level runtime knobs live in core.settings instead, which is where the
POSER_ environment prefix applies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, PositiveFloat, field_validator, model_validator

from poser.skeletons import SkeletonRegistry, get_skeleton, list_skeletons


class DataConfig(BaseModel):
    """Parameters governing how raw pose data is pre-processed."""

    fps: int = Field(25, ge=1, description="Frames per second of the source video.")
    T: int = Field(100, ge=2, description="Raw clip half-window in frames (preprocess_frame mode) OR clip length before padding (5D mode).")
    T2: int = Field(100, ge=2, description="Padded clip length fed to the model.")
    C: int = Field(3, ge=1, le=3, description="Channels per node (2=xy, 3=xyc). Training needs x and y.")
    M: int = Field(1, ge=1, description="Max individuals per frame.")
    denominator: float = Field(100.0, gt=0.0, description="Normalisation divisor for coordinates. Legacy: window = 2*fps/denominator when T_method='window'.")
    confidence_threshold: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Body points with a lower confidence count as missing, and detected bouts "
            "with a lower median confidence are left out. 0 keeps everything."
        ),
    )
    center_data: bool = True
    align_data: bool = True
    center_node: int = Field(0, ge=0, description="Node index used for centring (x/y offset subtracted).")
    head_node: int = Field(0, ge=0, description="Node index used for heading alignment.")
    transforms: List[str] = Field(
        default_factory=lambda: ["center", "align", "pad"],
        description='Ordered list of per-clip transforms to apply. Tokens: "center", "align", "pad", "pad_flip", "flipy".',
    )
    labels_to_ignore: List[str] = Field(
        default_factory=list,
        description="Names of behaviours to leave out of training.",
    )
    ideal_sample_no: Optional[int] = Field(None, description="Oversample to this many samples via dynamic augmentation. None = no oversampling.")
    T_method: Literal["pad", "window"] = Field(
        "pad",
        description=(
            '"pad" — use T directly as clip length. '
            '"window" — compute T from fps/denominator: T = 2*int(fps/denominator).'
        ),
    )

    @field_validator("T_method", mode="before")
    @classmethod
    def _refuse_interpolate(cls, value: Any) -> Any:
        """Tell configs written for earlier versions what to use instead."""
        if value == "interpolate":
            raise ValueError(
                "T_method \"interpolate\" was removed, because clips were never "
                "interpolated. Set T_method to \"pad\", which gives the same clips."
            )
        return value

    @model_validator(mode="after")
    def _resolve_window_T(self) -> "DataConfig":
        """If T_method=='window', override T from fps/denominator."""
        if self.T_method == "window":
            self.T = 2 * int(self.fps / self.denominator)
            if self.T < 2:
                raise ValueError(
                    "The clips have no frames: with T_method \"window\" their length "
                    f"is 2 * int(fps / denominator), and fps is {self.fps} and "
                    f"denominator is {self.denominator:g}. Set fps to the frame rate "
                    "of the video and denominator to no more than that, or set "
                    "T_method to \"pad\" and write the length as T."
                )
        return self

    @property
    def steps(self) -> List[str]:
        """What is done to every clip, in training and in decoding alike.

        These are the transforms, without "center" when center_data is off and
        without "align" when align_data is off. Clips are padded to T2 in any case.
        """
        steps = [
            step
            for step in self.transforms
            if (step != "center" or self.center_data)
            and (step != "align" or self.align_data)
        ]
        if "pad" not in steps and "pad_flip" not in steps:
            steps.append("pad")
        return steps


class ModelConfig(BaseModel):
    """Architecture hyper-parameters."""

    architecture: str = Field("st_gcn_3block", description="Registered architecture name.")
    layout: str | List[tuple[int, int]] = Field("auto", description="Skeleton layout name, or a list of edges: pairs of connected nodes, counted from 0. 'auto' builds a fully-connected graph from the data shape.")
    in_channels: int = Field(3, ge=1)
    num_class: int = Field(2, ge=2)
    num_nodes: int = Field(9, ge=2)
    edge_importance_weighting: bool = True
    dropout: float = Field(0.5, ge=0.0, le=1.0)

    @field_validator("num_class")
    @classmethod
    def at_least_two(cls, v: int) -> int:
        if v < 2:
            raise ValueError("num_class must be >= 2.")
        return v


class OptimiserConfig(BaseModel):
    """Optimiser and scheduler settings."""

    learning_rate: float = Field(1e-3, gt=0.0)
    weight_decay: float = Field(1e-4, ge=0.0)
    scheduler: Literal["cosine", "step", "reduce_on_plateau", "none"] = Field(
        "cosine",
        description=(
            "How the learning rate changes during training. "
            '"cosine": rises for warmup_epochs, then falls slowly to zero. '
            '"step": is divided by 10 after each third of max_epochs. '
            '"reduce_on_plateau": is halved when the validation loss has not '
            "improved for more than 5 epochs. "
            '"none": stays the same.'
        ),
    )
    warmup_epochs: int = Field(5, ge=0, description='Used by "cosine" only.')
    auto_lr: bool = Field(False, description="Run LR-finder before training.")


class TrainerConfig(BaseModel):
    """PyTorch Lightning Trainer settings."""

    max_epochs: int = Field(200, ge=1)
    batch_size: int = Field(32, ge=1)
    val_split: float = Field(0.2, gt=0.0, lt=1.0)
    accelerator: str = "auto"
    devices: int | str = "auto"
    precision: Literal["32", "16-mixed", "bf16-mixed"] = "32"
    early_stopping_patience: int = Field(20, ge=1)
    gradient_clip_val: float = Field(1.0, ge=0.0)
    log_every_n_steps: int = Field(10, ge=1)
    seed: int = 42

    weighted_random_sampler: bool = Field(
        True,
        description=(
            "Use WeightedRandomSampler to balance class frequencies. "
            "When ideal_sample_no is also set, the sampler draws exactly "
            "that many samples per epoch, inflating rare classes."
        ),
    )

    class_weights: Optional[List[PositiveFloat]] = Field(
        None,
        description=(
            "Per-class loss weights, each above 0 (length must equal num_class). They "
            "come on top of weighted_random_sampler, which has its own switch."
        ),
    )


class AugmentationConfig(BaseModel):
    """Random changes made to every clip each time it is trained on."""

    rotate: bool = Field(True, description="Turn the animal.")
    rotate_max_deg: float = Field(
        30.0, description="Largest turn to either side, in degrees."
    )
    jitter: bool = Field(True, description="Shift every body point on its own.")
    jitter_sigma: float = Field(
        2.0, description="Largest shift along x and along y, in pixels."
    )
    scale: bool = Field(True, description="Make the animal smaller or larger.")
    scale_range: tuple[float, float] = Field(
        (0.0, 3.0),
        description="Smallest and largest factor; 1 keeps the size, 2 doubles it.",
    )
    shear: bool = Field(False, description="Slant the animal.")
    shear_max: float = Field(
        1.0,
        description=(
            "Largest slant: how many pixels a point moves sideways for each pixel "
            "of distance from the centre."
        ),
    )
    roll: bool = Field(
        False,
        description=(
            "Shift the clip in time by up to 20 frames; what leaves at one end "
            "comes back at the other."
        ),
    )
    fragment: bool = Field(
        False,
        description=(
            "Cut a random piece of 10 to 60 frames, or up to the end of the clip, "
            "and repeat it to the length of the clip."
        ),
    )


class BehaviourSchema(BaseModel):
    """Maps integer label indices to behaviour names."""

    labels: Dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def sorted_keys(self) -> "BehaviourSchema":
        self.labels = dict(sorted(self.labels.items()))
        return self

    @classmethod
    def from_recording(cls, pose_file: Path) -> "BehaviourSchema | None":
        """Read the names saved beside a *_pose.npy file, None if there are none."""
        stem = pose_file.name.removesuffix("_pose.npy")
        path = pose_file.with_name(f"{stem}_schema.json")
        if not path.exists():
            return None
        # Frames outside every bout are labelled 0, whatever the file lists.
        return cls(labels={"0": "other", **json.loads(path.read_text(encoding="utf-8"))})

    @classmethod
    def merge(cls, schemas: list["BehaviourSchema"]) -> "BehaviourSchema":
        """Give every behaviour name of several recordings one number.

        The first recording keeps its numbers; new names get the next free ones.
        """
        labels = dict(schemas[0].labels)
        for schema in schemas[1:]:
            for name in schema.labels.values():
                if name not in labels.values():
                    labels[max(labels) + 1] = name
        return cls(labels=labels)

    def num_classes(self) -> int:
        return len(self.labels)

    def label_list(self) -> List[str]:
        return [self.labels[k] for k in sorted(self.labels)]


class TrainingConfig(BaseModel):
    """Full PoseR training configuration.

    Examples
    --------
    Load from YAML::

        cfg = TrainingConfig.from_yaml("decoder_config.yml")

    Build programmatically::

        cfg = TrainingConfig(
            model=ModelConfig(num_class=5, layout="zebrafish"),
            behaviour_schema=BehaviourSchema(labels={0: "swim", 1: "freeze", ...}),
        )
    """

    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimiser: OptimiserConfig = Field(default_factory=OptimiserConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    behaviour_schema: BehaviourSchema = Field(default_factory=BehaviourSchema)

    output_dir: Path = Field(Path("poser_runs"), description="Where to save checkpoints/logs.")
    run_name: str = Field("run", description="Sub-directory name for this run.")
    species: str = Field("zebrafish", description="Species tag (informational).")

    @model_validator(mode="after")
    def _take_nodes_from_the_skeleton(self) -> "TrainingConfig":
        """Take center_node and head_node from a named layout when neither is set."""
        neither_set = self.data.model_fields_set.isdisjoint({"center_node", "head_node"})
        if neither_set and self.model.layout in list_skeletons():
            skeleton = get_skeleton(self.model.layout)
            self.data = self.data.model_copy(
                update={
                    "center_node": skeleton.center_node,
                    "head_node": skeleton.head_node,
                }
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load a ``TrainingConfig`` from a YAML file.

        Supports the legacy flat ``decoder_config.yml`` format as well as
        the new nested format produced by :meth:`to_yaml`. Skeleton files
        (*.yaml) in the same folder can be used as the layout.
        """
        import yaml

        path = Path(path)
        # Windows would read letters that are not English in an encoding of its own.
        with open(path, encoding="utf-8") as fh:
            raw: Dict[str, Any] = yaml.safe_load(fh) or {}
        SkeletonRegistry.register_folder(path.parent)

        # --- legacy flat format compatibility ---
        if "model" not in raw and "layout" in raw:
            raw = _migrate_legacy(raw)
        # --- legacy data_cfg / train_cfg format (original decoder_config.yml) ---
        elif "data_cfg" in raw or "train_cfg" in raw:
            raw = _migrate_legacy_nested(raw)

        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> Path:
        """Serialise to a human-readable YAML file."""
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json")
        with open(path, "w") as fh:
            yaml.dump(data, fh, default_flow_style=False, sort_keys=False)
        return path

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_name

    def label_dict(self) -> Dict[int, str]:
        return self.behaviour_schema.labels


def _legacy_nodes(section: Dict[str, Any]) -> Dict[str, int]:
    """The nodes an old config sets, under the old names or the new ones.

    A node it does not set is left out, so that the skeleton can supply it.
    """
    nodes: Dict[str, int] = {}
    for name, old_name in (("center_node", "center"), ("head_node", "head")):
        node = section.get(name, section.get(old_name))
        if isinstance(node, (int, float)):
            nodes[name] = int(node)
    return nodes


def _migrate_legacy(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the old flat ``decoder_config.yml`` to the nested structure."""
    migrated: Dict[str, Any] = {}

    # Model
    migrated["model"] = {
        "layout": raw.get("layout", "zebrafish"),
        "num_nodes": raw.get("num_nodes", 9),
        "in_channels": raw.get("in_channels", 3),
        "dropout": raw.get("dropout", 0.5),
    }
    # Only when the file names it: the Train panel keeps its box otherwise.
    if "num_class" in raw:
        migrated["model"]["num_class"] = raw["num_class"]

    # Data
    migrated["data"] = {
        "T_method": "window" if raw.get("T") == "window" else "pad",
        "C": raw.get("C", raw.get("num_channels", 3)),
        "M": raw.get("M", 1),
        "denominator": raw.get("denominator", 100.0),
        "confidence_threshold": raw.get("confidence_threshold", 0.0),
        "center_data": raw.get(
            "center_data",
            raw.get("center") is not None or "center" in raw.get("transform", ["center"]),
        ),
        "align_data": raw.get("align_data", "align" in raw.get("transform", ["align"])),
        **_legacy_nodes(raw),
        "transforms": raw.get("transform", ["center", "align", "pad"]),
        "ideal_sample_no": raw.get("ideal_sample_no"),
    }
    # Only when the file names them: decoding takes the decoder's own otherwise.
    for key in ("fps", "T", "T2"):
        if key in raw and raw[key] != "window":
            migrated["data"][key] = raw[key]

    # Trainer
    migrated["trainer"] = {
        "batch_size": raw.get("batch_size", 32),
    }
    if "max_epochs" in raw:
        migrated["trainer"]["max_epochs"] = raw["max_epochs"]

    # Optimiser
    migrated["optimiser"] = {
        "learning_rate": raw.get("learning_rate", raw.get("lr", 1e-3)),
        "weight_decay": raw.get("weight_decay", 1e-4),
    }

    # Behaviour schema
    label_dict = raw.get("label_dict", raw.get("behaviour_dict", {}))
    if isinstance(label_dict, dict):
        # May be {name: idx} or {idx: name} — normalise to {int: str}
        norm: Dict[int, str] = {}
        for k, v in label_dict.items():
            if isinstance(k, int):
                norm[k] = str(v)
            elif isinstance(v, int):
                norm[int(v)] = str(k)
        migrated["behaviour_schema"] = {"labels": norm}

    # Pass-through fields
    for key in ("output_dir", "run_name", "species"):
        if key in raw:
            migrated[key] = raw[key]

    return migrated


def _migrate_legacy_nested(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert the original ``data_cfg`` / ``train_cfg`` YAML format."""
    # These files write the word None for a value that is not set.
    dc, tc = (
        {key: v for key, v in raw.get(section, {}).items() if v not in (None, "None")}
        for section in ("data_cfg", "train_cfg")
    )
    channels = tc.get("num_channels", dc.get("num_channels", dc.get("C", 3)))

    migrated: Dict[str, Any] = {}

    # Data
    if "T" in raw.get("data_cfg", {}) and "T" not in dc:  # None: whole bouts, up to T2
        dc["T"] = dc.get("T2", 100)
    migrated["data"] = {
        "T_method": "window" if dc.get("T") == "window" else "pad",
        "C": channels,
        "M": dc.get("M", 1),
        "denominator": dc.get("denominator", 100.0),
        "confidence_threshold": dc.get("confidence_threshold", 0.0),
        "center_data": dc.get("center") is not None
        or "center" in dc.get("transform", tc.get("transform", ["center"])),
        "align_data": "align" in dc.get("transform", tc.get("transform", ["align"])),
        **_legacy_nodes(dc),
        "transforms": tc.get("transform", dc.get("transform", ["center", "align", "pad"])),
        "labels_to_ignore": [str(name) for name in dc.get("labels_to_ignore", [])],
        "ideal_sample_no": dc.get("ideal_sample_no"),
    }
    # Only when the file names them: decoding takes the decoder's own otherwise.
    for key in ("fps", "T", "T2"):
        if key in dc and dc[key] != "window":
            migrated["data"][key] = dc[key]

    # Model
    v_nodes = dc.get("V", 9)
    migrated["model"] = {
        "layout": tc.get("graph_layout", tc.get("graph_layout_name", "custom")),
        "num_nodes": v_nodes,
        "in_channels": channels,
        "dropout": tc.get("dropout", 0.5),
    }
    # Only when the file names it: the Train panel keeps its box otherwise.
    for key in ("num_class", "numLabels"):  # numLabels wins
        if key in dc:
            migrated["model"]["num_class"] = dc[key]

    # Trainer
    migrated["trainer"] = {
        "batch_size": tc.get("batch_size", 32),
        "accelerator": tc.get("accelerator", "auto"),
        "early_stopping_patience": tc.get("patience", 20),
        "weighted_random_sampler": bool(dc.get("weighted_random_sampler", True)),
    }
    if "max_epochs" in tc:
        migrated["trainer"]["max_epochs"] = tc["max_epochs"]

    # Optimiser
    migrated["optimiser"] = {
        "auto_lr": bool(tc.get("auto_lr", False)),
        "learning_rate": tc.get("learning_rate", tc.get("lr", 1e-3)),
        "weight_decay": tc.get("weight_decay", 1e-4),
    }

    # Augmentation
    augment = bool(dc.get("augmentation", True))
    migrated["augmentation"] = {
        "rotate": augment,
        "jitter": augment,
        "scale": augment,
        "shear": False,
        "roll": False,
        "fragment": False,
    }

    # Behaviour schema from classification_dict
    cls_dict = dc.get("classification_dict", {})
    if cls_dict:
        # keys are ints → label indices; values are also ints in legacy → use index as name
        norm: Dict[int, str] = {}
        for k, v in cls_dict.items():
            norm[int(k)] = str(v)
        migrated["behaviour_schema"] = {"labels": norm}

    for key in ("output_dir", "run_name", "species"):
        if key in raw:
            migrated[key] = raw[key]

    return migrated

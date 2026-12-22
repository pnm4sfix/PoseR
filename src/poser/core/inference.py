"""Behaviour decoding: label every frame of a pose file with an ST-GCN decoder."""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..models.registry import describe_checkpoint
from ..models.st_gcn_aaai18_pylightning_3block import ST_GCN_18
from .dataset import PoseDataset
from .exceptions import CheckpointError, PoseFormatError
from .io import read_dlc, read_poser_coords, read_sleap
from .preprocessing import fill_missing, mirror_y
from .schemas.training import DataConfig

log = logging.getLogger(__name__)

# Further than this from a decoder's training data, in the spreads its input
# normalisation learned, and a channel is unreadable to it. Measured on the test
# recording: DeepLabCut pose 0 to 1 spreads on every channel, YOLO confidence 120.
_UNREADABLE_SDS = 10


def decoder_settings(checkpoint: dict) -> dict:
    """Read a decoder's preprocessing settings, filling in what it did not store.

    Every fallback is a fixed bug and must not regress (FR-B8):

        transform    data_cfg["transform"]; ["center", "align", "pad"] when falsy
        center_node  graph_cfg["center_node"], else graph_cfg["center"], else 0
        T            data_cfg["T"], else T2
        T2           data_cfg["T2"], else 100
        head_node    data_cfg["head"], else 0
        num_class    hyper_parameters["num_class"], else from fcn.weight's shape
        mirror_y     data_cfg["mirror_y"], else False if
                     data_cfg["preprocess_frame"] is true, else True
        fps          data_cfg["fps"], else None

    Args:
        checkpoint: A checkpoint dict, as torch.load returns it.

    Returns:
        Keys transform, center_node, T, T2, head_node, num_class, mirror_y and
        fps.
    """
    hp = checkpoint.get("hyper_parameters", {}) or {}
    data_cfg = hp.get("data_cfg", {}) or {}
    graph_cfg = hp.get("graph_cfg", {}) or {}
    return {
        # A stored None means "not recorded", not "skip". Skipping leaves the
        # decoder with data unlike its training data, and every frame comes out
        # as one class.
        "transform": data_cfg.get("transform") or ["center", "align", "pad"],
        # Released checkpoints name it "center", `poser model repair` writes
        # "center_node". Centring on the wrong node took accuracy from 0.951 to
        # 0.000 on the test bouts.
        "center_node": int(graph_cfg.get("center_node", graph_cfg.get("center", 0))),
        # T frames are cut around each frame, then padded to T2.
        "T": int(data_cfg.get("T", data_cfg.get("T2", 100))),
        "T2": int(data_cfg.get("T2", 100)),
        "head_node": int(data_cfg.get("head", 0)),
        "num_class": int(
            hp.get("num_class") or checkpoint["state_dict"]["fcn.weight"].shape[0]
        ),
        # Decoders trained on bouts saw them with y flipped, because bout
        # building flips image y, which points down (classification_data_to_bouts,
        # preprocess_bouts). Decoders trained per frame on *_pose.npy saw raw
        # image coordinates, until training flipped those too and stored
        # mirror_y. Skipping the flip mirrored every fish, so left turns
        # read as right: accuracy 0.081, against 0.935 with it.
        "mirror_y": data_cfg.get(
            "mirror_y", not data_cfg.get("preprocess_frame", False)
        ),
        "fps": data_cfg.get("fps"),
    }


def predictions_file_name(pose_path: str | Path) -> str:
    """Return the file name for pose_path's predictions, <stem>_predictions.npy.

    A *_pose.npy file loses its "_pose", so rec_pose.npy gives
    rec_predictions.npy, as rec.h5 does.
    """
    name = Path(pose_path).name
    if name.endswith("_pose.npy"):
        return name[: -len("_pose.npy")] + "_predictions.npy"
    return f"{Path(pose_path).stem}_predictions.npy"


class Inference:
    """Decode behaviour from a pose file: load the poses and decoder, label frames."""

    def __init__(self) -> None:
        self._model = None
        self._maybe_mirrored = False  # its training may not have flipped y
        self._settings: dict  # from decoder_settings
        self._architecture: dict  # from describe_checkpoint
        self._checkpoint: Path
        self._device: torch.device
        self._poses: dict[str, np.ndarray]  # each animal's pose, by its name
        self._pose: np.ndarray  # (C, T, V, M=1), the animal being decoded

    def model_load(
        self, path: Path, device: torch.device, config: DataConfig | None = None
    ) -> dict:
        """Load an ST-GCN decoder checkpoint onto device.

        The architecture is read from the weights, via
        models.registry.describe_checkpoint, not from stored metadata: four of
        the eight published checkpoints saved none (FR-B7). A checkpoint with no
        stored data_cfg still loads, with a warning, because its preprocessing
        falls back to config, or to defaults that may not match its training.

        Args:
            path: A .ckpt file written by training.
            device: Where to run, normally core.settings.resolve_device().
            config: Used only for what the checkpoint does not store: all
                settings when it stores no data_cfg, or the clip length T, which
                earlier versions of PoseR left out.

        Returns:
            The decoder's preprocessing settings, from decoder_settings, for the
            panel to show.

        Raises:
            FileNotFoundError: If path does not exist.
            CheckpointError: If the checkpoint cannot be rebuilt, for example
                because it is damaged or pickles a WindowsPath (FR-B9).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Decoder checkpoint not found: {path}")

        try:
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            architecture = describe_checkpoint(checkpoint)
        except NotImplementedError as exc:
            raise CheckpointError(
                f"{path.name} was saved on Windows and stores a Windows file path, "
                "which cannot be loaded on this system."
            ) from exc
        except Exception as exc:
            # A damaged or foreign file can fail in any way, here or in its weights.
            raise CheckpointError(
                f"{path.name} is damaged or is not a decoder that PoseR trained. "
                f"Pick another file. ({type(exc).__name__}: {exc})"
            ) from exc

        hp = checkpoint.get("hyper_parameters", {}) or {}
        settings = decoder_settings(checkpoint)
        if "data_cfg" not in hp and config is not None and config.model_fields_set:
            settings.update(
                transform=config.steps,
                center_node=config.center_node,
                T=config.T,
                T2=config.T2,
                head_node=config.head_node,
            )
            log.warning(
                "%s stores no data_cfg, so the config's settings are used. Its "
                "labels may be wrong if it was trained with other ones.",
                path.name,
            )
        elif "data_cfg" not in hp:
            log.warning(
                "%s stores no data_cfg, so its preprocessing falls back to defaults "
                "and its labels may be wrong. Run 'poser model repair' to embed "
                "the settings it was trained with.",
                path.name,
            )
        graph_cfg, data_cfg = hp.get("graph_cfg") or {}, hp.get("data_cfg") or {}
        if "T" not in data_cfg and config and config.model_fields_set & {"T", "T2"}:
            # Whoever set only T2 in the config trained with the default T.
            settings["T"] = config.T
        # Earlier versions of from_training_config stored num_nodes_override but
        # no mirror_y. No released decoder has num_nodes_override.
        self._maybe_mirrored = (
            "num_nodes_override" in graph_cfg and "mirror_y" not in data_cfg
        )

        model = ST_GCN_18.load_from_checkpoint(
            str(path),
            map_location=device,
            weights_only=False,
            # The network's shape, read from the weights (FR-B7).
            in_channels=architecture["in_channels"],
            num_class=architecture["num_class"],
            graph_cfg=architecture["graph_cfg"],
        )

        self._model = model.eval().to(device)
        self._settings = settings
        self._architecture = architecture
        self._checkpoint = path
        self._device = device
        return settings

    def input_load(
        self, path: Path | None = None, coords_data: dict | None = None
    ) -> str:
        """Load the pose of every animal, and select the first one.

        Tried in order (FR-B2): .npy array, DeepLabCut .h5/.csv, SLEAP .h5,
        PoseR-native coords .h5, then coords_data already loaded by the Data
        panel.

        Args:
            path: A pose file, or None to use coords_data alone.
            coords_data: {individual: {"x", "y", "ci"}}, each (V, T).

        Returns:
            Which form was used, for the panel to report.

        Raises:
            PoseFormatError: If no form gives a pose array.
        """
        pose_path = Path(path) if path else None
        poses, form, file_error = {}, "", None

        if pose_path is not None and pose_path.exists():
            try:
                poses, form = self._read_pose_file(pose_path)
            except PoseFormatError as exc:
                file_error = exc

        if not poses and coords_data:
            poses = self._coords_to_poses(coords_data)
            form = "coords loaded by the Data panel"

        if not poses:
            if file_error and pose_path.suffix == ".npy":
                raise file_error  # it names the shape of the array
            raise PoseFormatError(
                f"Could not build a pose array. Pose path: {path or '(none)'}\n"
                "Supported inputs: *_pose.npy, DeepLabCut .h5 / .csv, SLEAP .h5, "
                "PoseR-native coords .h5, or a file loaded in the Data panel."
            ) from file_error

        self._poses = poses
        self.individual_select(self.individuals[0])
        return form

    @property
    def individuals(self) -> list[str]:
        """Names of the animals in the loaded pose."""
        return list(self._poses)

    def individual_select(self, name: str) -> None:
        """Make name the animal that input_adapt and iter_predictions work on.

        A decoder is trained on one animal at a time, and gives one label per
        frame for all it is shown, so animals are never decoded together.
        """
        self._pose = self._poses[name]

    @property
    def n_frames(self) -> int:
        """Frames in the selected animal's pose, for progress."""
        return self._pose.shape[1]

    def input_adapt(self) -> list[str]:
        """Compare the animal's pose with the decoder's training data, fixing confidence.

        The decoder's input normalisation stores the mean and spread of every
        channel it was trained on. A channel more than _UNREADABLE_SDS spreads
        away is something it cannot read: YOLO confidences near 0.85 sat 120
        spreads from the 1.00 a DeepLabCut-trained decoder saw, and decoded as
        one class throughout (accuracy 0.000, against 0.935 once replaced).

        Confidence that far off is replaced by the decoder's training value,
        which tells it "detected" in the terms it learned; points never
        detected keep 0. Body-point positions that far off cannot be repaired
        here, so they are only reported.

        A decoder trained by an earlier version is reported too: it does not say
        whether it learned left and right the other way round.

        Returns:
            One message per problem, for the panel to show. Empty when the pose
            looks like the decoder's training data.

        Raises:
            RuntimeError: If model_load or input_load has not been called.
            ValueError: If the pose has a different number of body points or
                channels from the decoder's training data.
        """
        if self._model is None or not hasattr(self, "_pose"):
            raise RuntimeError("Call model_load and input_load first.")
        self._check_pose_fits_decoder()
        messages = []
        if self._maybe_mirrored:
            messages.append(
                f"{self._checkpoint.name} was trained by an earlier version of "
                "PoseR. If it was trained on *_pose.npy files, it confuses left "
                "and right, so train it again."
            )
        norm = self._model.data_bn
        if not isinstance(norm, torch.nn.BatchNorm1d):
            return messages  # built without input normalisation: nothing to compare

        n_channels = self._decoder_pose.shape[0]
        # The decoder normalises its input laid out as (body point, channel).
        trained_mean = norm.running_mean.view(-1, n_channels).cpu().numpy()
        trained_std = norm.running_var.sqrt().view(-1, n_channels).cpu().numpy()
        windows = self._windows()
        picks = np.linspace(0, len(windows) - 1, min(len(windows), 256)).astype(int)
        sample = np.stack([windows[i][0].numpy() for i in picks])  # (n, C, T, V, M)
        seen_mean = sample.mean(axis=(0, 2, 4)).T  # (V, C)
        # A floor on the spread: the centre node sits at exactly 0 after centring.
        spreads_away = np.abs(seen_mean - trained_mean) / np.maximum(trained_std, 1e-3)
        distance = np.median(spreads_away, axis=0)  # one value per channel

        # x and y are compared after the fish is rotated head-up, so a problem
        # in either is reported as positions, not by an axis the user never sees.
        positions = distance[:2].max()
        if positions > _UNREADABLE_SDS:
            messages.append(
                f"Body-point positions sit {positions:.0f} spreads from what "
                f"{self._checkpoint.name} was trained on, so its labels may be "
                "wrong. Check it was trained on this skeleton and camera setup."
            )
        if n_channels > 2 and distance[2] > _UNREADABLE_SDS:
            trained = trained_mean[:, 2]
            detected = self._pose[2] > 0
            self._pose[2] = np.where(detected, trained[None, :, None], 0)
            messages.append(
                f"Confidence values sit {distance[2]:.0f} spreads from what "
                f"{self._checkpoint.name} was trained on (mean "
                f"{seen_mean[:, 2].mean():.2f} against {trained.mean():.2f}), so "
                f"they were set to {trained.mean():.2f}."
            )
        for message in messages:
            log.warning(message)
        return messages

    def iter_predictions(
        self, batch_size: int = 64, frames: list[int] | None = None
    ) -> Iterator[np.ndarray]:
        """Yield the selected animal's labels batch by batch, in frame order.

        Each frame is labelled from the T-frame window centred on it,
        preprocessed as in training. Concatenated, the batches give one label
        per frame, and their running length is the progress.

        Args:
            batch_size: Windows per forward pass. Lower it if the GPU runs out
                of memory; it does not change the labels.
            frames: Label only these frames, in this order. None labels all.

        Raises:
            RuntimeError: If model_load or input_load has not been called.
            ValueError: If the pose has a different number of body points or
                channels from the decoder's training data.
        """
        if self._model is None or not hasattr(self, "_pose"):
            raise RuntimeError("Call model_load and input_load first.")
        self._check_pose_fits_decoder()

        windows = self._windows()
        if frames is not None:
            windows = Subset(windows, frames)
        loader = DataLoader(windows, batch_size=batch_size, shuffle=False)
        for batch, _ in loader:
            with torch.no_grad():
                scores = self._model(batch.to(self._device))
            yield scores.argmax(dim=-1).cpu().numpy()

    def predictions_save(self, predictions: np.ndarray, path: Path) -> Path:
        """Write predictions to path as .npy, and to a .csv of that stem beside it.

        The .csv has columns frame,predicted_label. predictions_file_name gives
        the usual name for path.
        """
        path = Path(path)
        # Through a file object, so np.save keeps the name it is given instead
        # of adding .npy to one without it.
        with open(path, "wb") as fh:
            np.save(fh, predictions)

        with open(path.with_suffix(".csv"), "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["frame", "predicted_label"])
            writer.writerows(enumerate(predictions.tolist()))
        return path

    @property
    def _decoder_pose(self) -> np.ndarray:
        """The pose, without confidence for a decoder trained on x and y only."""
        return self._pose[:2] if self._architecture["in_channels"] == 2 else self._pose

    def _windows(self) -> PoseDataset:
        """One window per frame, prepared exactly as the decoder's training data."""
        settings = self._settings
        pose = self._decoder_pose
        if settings["mirror_y"]:
            pose = mirror_y(pose)
        return PoseDataset(
            data=pose,
            labels=np.zeros(pose.shape[1], dtype=np.int64),  # unused, but required
            preprocess_frame=True,  # one window per frame, centred on it
            window_size=settings["T"],
            T=settings["T2"],
            transform=settings["transform"],
            center_node=settings["center_node"],
            head_node=settings["head_node"],
            num_class=settings["num_class"],
            C=pose.shape[0],
            augmentation=None,
        )

    def _check_pose_fits_decoder(self) -> None:
        """Fail with a plain message, not a torch matrix-size error, on a mismatch."""
        n_channels, _, n_nodes, _ = self._decoder_pose.shape
        expected_nodes = self._architecture["num_nodes"]
        expected_channels = self._architecture["in_channels"]
        if n_nodes != expected_nodes:
            raise ValueError(
                f"The pose has {n_nodes} body points, but {self._checkpoint.name} "
                f"was trained on {expected_nodes}. Pick a decoder trained on this "
                "skeleton."
            )
        if n_channels != expected_channels:
            raise ValueError(
                f"The pose has {n_channels} channels per body point, but "
                f"{self._checkpoint.name} expects {expected_channels}."
            )

    @staticmethod
    def _read_pose_file(path: Path) -> tuple[dict[str, np.ndarray], str]:
        """Read each animal's pose, (C, T, V, M=1), and the form the file was in.

        Raises:
            PoseFormatError: If no reader recognises the file. The message
                names what each reader rejected it for.
        """
        if path.suffix == ".npy":
            pose = np.load(path).astype(np.float32)
            if pose.ndim == 3:  # (C, T, V) with no individual axis
                pose = pose[..., np.newaxis]
            if pose.ndim != 4:
                raise PoseFormatError(
                    f"{path.name} holds an array of shape {pose.shape}, but a pose has "
                    "the shape (C, T, V, M): channels, frames, body points, animals."
                )
            poses = {f"ind{m + 1}": pose[..., [m]] for m in range(pose.shape[-1])}
            return poses, "*_pose.npy"

        readers = (
            ("DeepLabCut", read_dlc),
            ("SLEAP", read_sleap),
            ("PoseR-native", read_poser_coords),
        )
        failures = []
        for form, read in readers:
            try:
                return Inference._coords_to_poses(read(path)), form
            except Exception as exc:
                # Format probe: any parse failure just means "not this format".
                failures.append(f"{form}: {type(exc).__name__}: {exc}")
        raise PoseFormatError(
            f"{path.name} is not a readable pose file. Tried:\n  "
            + "\n  ".join(failures)
        )

    @staticmethod
    def _coords_to_poses(coords_data: dict) -> dict[str, np.ndarray]:
        """Convert {individual: {"x", "y", "ci"}} to a (C=3, T, V, M=1) array each.

        Values may be DataFrames or arrays, each (V, T); a 1-D array is a single
        node. NaN becomes 0.
        """
        poses = {}
        for individual, coords in coords_data.items():
            channels = [
                np.atleast_2d(np.array(coords[key], dtype=np.float32))
                for key in ("x", "y", "ci")
            ]
            pose = fill_missing(np.stack(channels))  # (C, V, T)
            poses[individual] = pose.swapaxes(1, 2)[..., np.newaxis]
        return poses

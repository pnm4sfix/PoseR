"""Tests for poser.core.identity.files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from poser.core.exceptions import IdentityError
from poser.core.identity.files import read_mask_files, save_names
from poser.core.identity.pipeline import IdentityPipeline
from poser.core.identity.project import IdentityProject
from poser.core.identity.recording import Recording
from poser.core.io import read_coords
from poser.core.schemas.identity import Masks, PieceNames

from ...conftest import FRAME_STEP, LENGTH, MOMENTS, SCALE


def _write_mask_file(path, outlines: np.ndarray, moments: list[int], **about) -> None:
    np.savez(
        path,
        frame_ids=np.array(moments),
        packed_masks=np.packbits(
            outlines.reshape(len(outlines), -1), axis=1, bitorder="little"
        ),
        mask_shape=np.array(outlines.shape[1:]),
        metadata_json=json.dumps({"nframes": 4, "frame_stride": 12, **about}),
    )


def test_mask_files_become_one_image_per_moment(tmp_path):
    first, second = np.zeros((2, 3, 5), bool), np.zeros((1, 3, 5), bool)
    first[:, 0, 1:4] = True
    second[0, 0, 3:] = True
    paths = [tmp_path / "one.npz", tmp_path / "two.npz"]
    _write_mask_file(paths[0], first, [0, 2])
    _write_mask_file(paths[1], second, [2])

    masks = read_mask_files(paths)

    assert masks.frame_step == 12
    assert masks.images.shape == (4, 3, 5)
    assert masks.images[0, 0].tolist() == [0, 1, 1, 1, 0]
    assert masks.images[2, 0].tolist() == [0, 1, 1, 2, 2]  # the later file wins
    assert not masks.images[[1, 3]].any()


def test_wrong_mask_files_are_named(tmp_path):
    good, other = tmp_path / "good.npz", tmp_path / "other.npz"
    _write_mask_file(good, np.ones((1, 3, 5), bool), [0])

    np.savez(other, something=np.ones(3))
    with pytest.raises(IdentityError, match="other.npz is not a mask file"):
        read_mask_files([good, other])
    _write_mask_file(other, np.ones((1, 4, 5), bool), [0])
    with pytest.raises(IdentityError, match="other.npz belongs to another video"):
        read_mask_files([good, other])
    _write_mask_file(other, np.ones((1, 3, 5), bool), [9], nframes=10)
    with pytest.raises(IdentityError, match="other.npz belongs to another video"):
        read_mask_files([good, other])


def test_saved_names_open_as_a_pose_file_and_as_a_table(cage, tmp_path):
    masks = cage.masks.copy()
    masks[18:22] = 0
    recording = Recording(Masks(masks), cage.video_path, frames_per_moment=FRAME_STEP)
    project = IdentityProject(IdentityPipeline(recording), ["A1", "A2", "A3"])
    found = PieceNames(np.array([0, 1, 2, 0, 1, -1]), np.full(6, 0.8))
    project.pipeline.names = found
    project.pipeline.head_right[:] = 0.9
    project.give(1, 1)
    path = tmp_path / "cage.avi_identity_poser_coords.h5"

    table_path = save_names(project, path)

    table = pd.read_csv(table_path, keep_default_na=False)
    assert table["animal"].value_counts().to_dict() == {
        "A1": 36,
        "A2": 36,
        "A3": 18,
        "": 18,
    }
    assert table.loc[1, ["animal", "confidence"]].tolist() == ["A2", 1.0]

    saved = read_coords(str(path))
    assert list(saved) == ["A1", "A2", "A3"]
    x, ci = np.asarray(saved["A1"]["x"]), np.asarray(saved["A1"]["ci"])
    assert x.shape == (3, MOMENTS * FRAME_STEP)
    # The frames between two masks are filled in.
    middle = (x[1, 0] + x[1, FRAME_STEP]) / 2
    assert x[1, FRAME_STEP // 2] == pytest.approx(middle)
    # Nobody knows where a hidden animal is.
    assert np.isfinite(x[:, : 17 * FRAME_STEP]).all()
    assert np.isnan(x[:, 17 * FRAME_STEP + 1 : 22 * FRAME_STEP]).all()
    # Head and tail lie half a body from the centre, and are less sure.
    assert x[0, 0] - x[1, 0] == pytest.approx(LENGTH * SCALE / 2, rel=0.05)
    assert ci[:, 0].tolist() == pytest.approx([0.72, 0.8, 0.72])

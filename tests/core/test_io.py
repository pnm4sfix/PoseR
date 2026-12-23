"""Tests for poser.core.io."""

from __future__ import annotations

import numpy as np
import pytest
import tables as tb

from poser.core.exceptions import (
    BehaviourWriteError,
    PoseFormatError,
    PoseRError,
    UnsupportedFormatError,
)
from poser.core.io import (
    animal_file_stem,
    convert_dlc_to_ctvm,
    read_classification_h5,
    read_coords,
    read_dlc,
    read_poser_coords,
    read_sleap,
    save_coords_as,
    save_coords_to_h5,
    save_to_h5,
)

from .conftest import T, V

COORD_KEYS = {"x", "y", "ci"}


# --- readers ---------------------------------------------------------------


@pytest.mark.parametrize("fixture_name", ["dlc_h5", "dlc_csv"])
def test_read_dlc_handles_both_extensions(request, fixture_name):
    coords = read_dlc(request.getfixturevalue(fixture_name))
    assert list(coords) == ["individual1"]
    assert set(coords["individual1"]) == COORD_KEYS
    assert coords["individual1"]["x"].shape == (V, T)


def test_read_dlc_returns_dataframes(dlc_h5):
    import pandas as pd

    coords = read_dlc(dlc_h5)["individual1"]
    assert all(isinstance(coords[key], pd.DataFrame) for key in COORD_KEYS)


def test_read_dlc_preserves_values(dlc_h5, xy_ci):
    x, _, _ = xy_ci
    coords = read_dlc(dlc_h5)["individual1"]
    np.testing.assert_allclose(coords["x"].to_numpy(), x)


def test_cleaning_fills_x_and_y_but_not_confidence(tmp_path, dlc_frame):
    # Confidence was interpolated too, so an empty cell came back as a number.
    dlc_frame.iloc[3] = np.nan  # a frame without a detection
    dlc_frame.iloc[8, 2] = 0.1  # node0 is uncertain
    path = tmp_path / "gaps.h5"
    dlc_frame.to_hdf(path, key="df_with_missing", mode="w")
    raw = read_dlc(path)["individual1"]

    clean = read_dlc(path, clean=True)["individual1"]

    np.testing.assert_array_equal(clean["ci"], raw["ci"])
    for key in ("x", "y"):
        node0 = raw[key].iloc[0]
        assert clean[key].iloc[0, 3] == pytest.approx((node0[2] + node0[4]) / 2)
        assert clean[key].iloc[0, 8] == pytest.approx((node0[7] + node0[9]) / 2)


def test_read_dlc_rejects_other_extensions(tmp_path):
    path = tmp_path / "recording.txt"
    path.write_text("not a pose file")
    with pytest.raises(ValueError):
        read_dlc(path)


def test_read_dlc_keeps_the_animals_of_a_multi_animal_file(two_mice_dlc, xy_ci):
    # The "individuals" header was looked for among the frames, so it was missed.
    x, y, ci = xy_ci
    coords = read_dlc(two_mice_dlc)
    assert list(coords) == ["mouse1", "mouse2"]
    for key, values in {"x": x, "y": y, "ci": ci}.items():
        np.testing.assert_allclose(coords["mouse1"][key], values)
        np.testing.assert_allclose(coords["mouse2"][key], values + 100)


def test_a_csv_whose_first_frame_is_empty_is_read_whole(tmp_path, dlc_frame):
    # pandas took the empty row for the name of the index, and frame 0 was gone.
    dlc_frame.iloc[0] = np.nan
    path = tmp_path / "late.csv"
    dlc_frame.to_csv(path)

    x = read_dlc(path)["individual1"]["x"]

    assert list(x.columns) == list(range(T))
    np.testing.assert_allclose(x, dlc_frame.iloc[:, ::3].T)


def test_read_sleap_reads_every_track_of_an_analysis_export(sleap_h5, xy_ci):
    # Only groups were looked for, so an export of arrays gave an empty result.
    x, y, ci = xy_ci
    coords = read_sleap(sleap_h5)
    assert list(coords) == ["ind1", "ind2"]
    np.testing.assert_allclose(coords["ind1"]["x"], x)
    np.testing.assert_allclose(coords["ind1"]["y"], y)
    np.testing.assert_allclose(coords["ind1"]["ci"], ci)
    np.testing.assert_allclose(coords["ind2"]["x"], x + 100)
    np.testing.assert_allclose(coords["ind2"]["ci"], ci / 2)


def test_read_sleap_still_reads_one_group_per_animal(grouped_h5, xy_ci):
    x, _, _ = xy_ci
    coords = read_sleap(grouped_h5)
    assert list(coords) == ["track0"]
    assert set(coords["track0"]) == COORD_KEYS
    np.testing.assert_allclose(coords["track0"]["x"], x)


def test_read_poser_coords_round_trips(tmp_path, xy_ci):
    x, y, ci = xy_ci
    written = save_coords_to_h5(
        {"1": {"x": x, "y": y, "ci": ci}}, tmp_path / "rec.avi"
    )
    coords = read_poser_coords(written)
    assert list(coords) == ["1"]
    np.testing.assert_allclose(coords["1"]["x"], x)
    np.testing.assert_allclose(coords["1"]["ci"], ci)


# --- format detection ------------------------------------------------------


def test_read_coords_detects_dlc(dlc_h5):
    assert list(read_coords(dlc_h5)) == ["individual1"]


def test_read_coords_detects_sleap(sleap_h5):
    assert list(read_coords(sleap_h5)) == ["ind1", "ind2"]


@pytest.mark.parametrize("file_format", ["dlc", "sleap", "poser_coords"])
def test_points_below_the_confidence_threshold_are_missing(
    file_format, tmp_path, dlc_frame, xy_ci
):
    # The threshold was used with clean=True only, and for DeepLabCut files only.
    x, y, ci = xy_ci
    ci[2, 7] = dlc_frame.iloc[7, 2 * 3 + 2] = 0.3
    path = tmp_path / f"rec.{file_format}.h5"
    if file_format == "dlc":
        dlc_frame.to_hdf(path, key="df_with_missing", mode="w")
    elif file_format == "sleap":
        with tb.open_file(str(path), mode="w") as f:
            f.create_array("/", "tracks", np.stack([x, y])[None])
            f.create_array("/", "point_scores", ci[None])
    else:
        path = save_coords_to_h5({"1": {"x": x, "y": y, "ci": ci}}, path)
    uncertain = ci < 0.5

    [everything] = read_coords(path).values()
    [certain] = read_coords(path, confidence_threshold=0.5).values()

    np.testing.assert_allclose(everything["x"], x)
    np.testing.assert_allclose(certain["x"], np.where(uncertain, np.nan, x))
    np.testing.assert_allclose(certain["y"], np.where(uncertain, np.nan, y))
    np.testing.assert_allclose(certain["ci"], ci)


def test_read_coords_shortcuts_on_poser_coords_in_name(tmp_path, xy_ci):
    x, y, ci = xy_ci
    written = save_coords_to_h5(
        {"1": {"x": x, "y": y, "ci": ci}}, tmp_path / "rec.avi"
    )
    assert "poser_coords" in written
    assert list(read_coords(written)) == ["1"]


def test_read_coords_raises_when_no_reader_matches(tmp_path):
    path = tmp_path / "recording.txt"
    path.write_text("not a pose file")
    with pytest.raises(PoseFormatError) as excinfo:
        read_coords(path)
    assert isinstance(excinfo.value, PoseRError)


def test_a_file_without_animals_is_not_read_as_an_empty_recording(tmp_path):
    path = save_coords_as({}, tmp_path / "nobody.h5")
    with pytest.raises(PoseFormatError, match="holds no animals"):
        read_coords(path)


def test_read_coords_error_names_every_reader_tried(tmp_path):
    path = tmp_path / "recording.txt"
    path.write_text("not a pose file")
    with pytest.raises(PoseFormatError) as excinfo:
        read_coords(path)
    message = str(excinfo.value)
    assert "DeepLabCut" in message
    assert "SLEAP" in message
    assert "PoseR-native" in message


def test_read_coords_error_chains_the_last_failure(tmp_path):
    path = tmp_path / "recording.txt"
    path.write_text("not a pose file")
    with pytest.raises(PoseFormatError) as excinfo:
        read_coords(path)
    assert excinfo.value.__cause__ is not None


# --- classification round-trip --------------------------------------------


def test_classification_round_trip(tmp_path, classification_data, behaviour_schema):
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    back = read_classification_h5(written)
    assert list(back) == [1]
    assert back[1][1]["classification"] == "swim"
    assert back[1][2]["classification"] == "turn"


def test_classification_keys_are_one_based(
    tmp_path, classification_data, behaviour_schema
):
    # The file stores behaviour numbers 0 and 1; the reader returns 1 and 2.
    assert sorted(classification_data[1]) == [0, 1]
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    assert sorted(read_classification_h5(written)[1]) == [1, 2]


def test_classification_splits_coords_and_ci(
    tmp_path, classification_data, behaviour_schema
):
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    bout = read_classification_h5(written)[1][1]
    n = V * 10
    assert bout["coords"].shape == (n, 3)
    assert bout["ci"].shape == (n,)
    np.testing.assert_allclose(bout["coords"], classification_data[1][0]["coords"])


def test_classification_reports_the_stored_node_count(
    tmp_path, classification_data, behaviour_schema
):
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    bouts = read_classification_h5(written)[1]
    assert [bout["n_nodes"] for bout in bouts.values()] == [V, V]


def test_saving_again_replaces_the_labels(
    tmp_path, classification_data, behaviour_schema
):
    # The second save failed and left the old label in the file.
    save_to_h5(classification_data, tmp_path / "rec.avi", V, behaviour_schema)
    classification_data[1][0]["classification"] = "turn"
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    assert read_classification_h5(written)[1][1]["classification"] == "turn"


def test_a_failed_save_keeps_the_labels_saved_before(
    tmp_path, classification_data, behaviour_schema
):
    written = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    del classification_data[1][1]["ci"]
    with pytest.raises(BehaviourWriteError):
        save_to_h5(classification_data, tmp_path / "rec.avi", V, behaviour_schema)
    assert sorted(read_classification_h5(written)[1]) == [1, 2]


def test_animals_keep_their_names(tmp_path, classification_data, behaviour_schema):
    named = {"ind1": classification_data[1], 2: classification_data[1]}
    written = save_to_h5(named, tmp_path / "rec.avi", V, behaviour_schema)
    assert set(read_classification_h5(written)) == {"ind1", 2}


def test_save_to_h5_raises_on_malformed_bout(tmp_path, behaviour_schema):
    incomplete = {1: {0: {"classification": "swim", "coords": np.zeros((10, 3))}}}
    with pytest.raises(BehaviourWriteError) as excinfo:
        save_to_h5(incomplete, tmp_path / "rec.avi", V, behaviour_schema)
    assert excinfo.value.__cause__ is not None


def test_writers_name_output_after_the_video(tmp_path, xy_ci, classification_data, behaviour_schema):
    x, y, ci = xy_ci
    coords_path = save_coords_to_h5(
        {"1": {"x": x, "y": y, "ci": ci}}, tmp_path / "rec.avi"
    )
    cls_path = save_to_h5(
        classification_data, tmp_path / "rec.avi", V, behaviour_schema
    )
    assert coords_path.endswith("rec.avi_poser_coords.h5")
    assert cls_path.endswith("rec.avi_classification.h5")


def test_save_coords_as_writes_exactly_the_given_path(tmp_path, xy_ci):
    # The pose page saves wherever the user chose, under any name.
    x, y, ci = xy_ci
    written = save_coords_as({"1": {"x": x, "y": y, "ci": ci}}, tmp_path / "fish1.h5")
    assert written == str(tmp_path / "fish1.h5")
    # No poser_coords in the name, so read_coords finds the format by trying.
    np.testing.assert_allclose(read_coords(written)["1"]["x"], x)


# --- CTVM conversion -------------------------------------------------------


@pytest.mark.parametrize("fixture_name", ["dlc_h5", "dlc_csv"])
def test_convert_dlc_to_ctvm_shape(request, fixture_name):
    array = convert_dlc_to_ctvm(request.getfixturevalue(fixture_name))
    assert array.shape == (3, T, V, 1)


def test_convert_dlc_to_ctvm_gives_each_animal_its_own_slot(two_mice_dlc, xy_ci):
    array = convert_dlc_to_ctvm(two_mice_dlc)
    mouse1 = np.stack(xy_ci).swapaxes(1, 2)  # (C, T, V)
    assert array.shape == (3, T, V, 2)
    np.testing.assert_allclose(array[..., 0], mouse1)
    np.testing.assert_allclose(array[..., 1], mouse1 + 100)


def test_convert_dlc_to_ctvm_rejects_other_extensions(tmp_path):
    path = tmp_path / "recording.txt"
    path.write_text("not a pose file")
    with pytest.raises(UnsupportedFormatError) as excinfo:
        convert_dlc_to_ctvm(path)
    assert isinstance(excinfo.value, PoseFormatError)


def test_an_animals_name_becomes_part_of_a_file_name_that_windows_takes():
    assert animal_file_stem("rec", "male/1") == "rec_male_1"
    assert animal_file_stem("rec", '<a>:"b"\\|?*') == "rec__a___b_____"
    assert animal_file_stem("rec", "Mäuse 2 (alt)") == "rec_Mäuse 2 (alt)"

"""A person opens a recording: the first thing anybody does in PoseR."""

from __future__ import annotations

from poser.core.session import get_session


def test_a_pose_file_opens_in_the_viewer(viewer, open_panel, recording):
    data = open_panel("data")
    get_session(viewer).add(recording / "test_DLC_file.h5")
    data._refresh_table()
    data._session_list.setCurrentRow(0)

    data._on_activate()

    assert [layer.name for layer in viewer.layers] == ["test_DLC_file_points"]


def test_the_command_line_lists_the_skeletons(run_poser):
    done = run_poser("skeleton", "list")

    assert done.returncode == 0, done.stdout + done.stderr
    assert "zebrafish" in done.stdout

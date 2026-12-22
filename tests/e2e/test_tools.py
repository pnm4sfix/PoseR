"""A person sets PoseR up and uses the tools around it."""

from __future__ import annotations

import json
import os


def test_install_torch_repairs_a_pytorch_that_does_not_start(
    run_poser, tmp_path, monkeypatch
):
    # Both packages are found before the real ones: a PyTorch that cannot be loaded, and
    # a pip that only writes down what it is asked for.
    packages = tmp_path / "packages"
    packages.mkdir()
    (packages / "torch.py").write_text("raise ImportError('PyTorch is broken')")
    (packages / "pip.py").write_text(
        "import json, sys\n"
        "with open('asked.jsonl', 'a') as file:\n"
        "    print(json.dumps(sys.argv[1:]), file=file)\n"
    )
    search_path = [str(packages), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, search_path)))

    done = run_poser("install-torch", "--cpu")

    assert done.returncode == 0, done.stdout + done.stderr
    lines = (tmp_path / "asked.jsonl").read_text().splitlines()
    replace, complete = (json.loads(line) for line in lines)
    assert "--force-reinstall" in replace
    for command in (replace, complete):
        index = command[command.index("--index-url") + 1]
        assert index == "https://download.pytorch.org/whl/cpu"

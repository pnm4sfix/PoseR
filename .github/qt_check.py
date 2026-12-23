"""Create a Qt application in new processes and count how often that gets stuck.

Only here to find out why the tests stop on GitHub's Windows machines.
"""

import os
import subprocess
import sys
from importlib.metadata import version

import psutil

LIBRARIES = "import torch, cv2, av, tables, vispy, napari, ultralytics; "
CREATE = "from PyQt5.QtWidgets import QApplication; app = QApplication([])"
TIMES = 8


def say(message: str) -> None:
    message = message.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    print(f"::notice::{message}", flush=True)


def look_inside(pid: int) -> str:
    """Return where the Python process below pid is, with the calls into the system."""
    processes = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
    command = ["py-spy", "dump", "--native", "--pid", str(processes[-1].pid)]
    found = subprocess.run(command, capture_output=True, text=True)
    return found.stdout + found.stderr


packages = ("PyQt5", "PyQt5-Qt5", "PyQt5-sip", "pytest-qt", "napari", "vispy", "torch")
say(", ".join(f"{package} {version(package)}" for package in packages))
for name, imports in {"alone": "", "after the libraries": LIBRARIES}.items():
    stuck = crashed = 0
    where = ""
    for _ in range(TIMES):
        process = subprocess.Popen([sys.executable, "-c", imports + CREATE])
        try:
            crashed += process.wait(timeout=90) != 0
        except subprocess.TimeoutExpired:
            stuck += 1
            where = where or look_inside(process.pid)
            process.kill()
    say(f"{name}: {stuck} of {TIMES} stuck, {crashed} crashed\n{where}")

words = subprocess.Popen(
    [sys.executable, "-c", CREATE],
    env={**os.environ, "QT_DEBUG_PLUGINS": "1"},
    stderr=subprocess.PIPE,
    text=True,
)
try:
    said = words.communicate(timeout=60)[1]
except subprocess.TimeoutExpired:
    words.kill()
    said = words.communicate()[1]
say(f"What Qt says, exit code {words.returncode}:\n{said[-3500:]}")

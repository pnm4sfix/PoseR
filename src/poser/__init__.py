import warnings
from importlib import import_module
from importlib.util import find_spec

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

if find_spec("torch") is None:
    warnings.warn(
        "\n"
        "PyTorch is not installed. PoseR requires PyTorch to run inference and training.\n"
        "Install the right build for your hardware:\n"
        "  GPU (auto-detect):  poser install-torch\n"
        "  GPU CUDA 12.6:      pip install torch torchvision "
        "--index-url https://download.pytorch.org/whl/cu126\n"
        "  CPU only:           pip install torch torchvision\n",
        stacklevel=2,
    )

# The module of each public name. It is imported when the name is first used, because
# `poser install-torch` loads this file too and has to start without PyTorch.
_MODULE_OF = {
    # Legacy
    "PoserWidget": "poser._widget",
    "HyperParams": "poser._loader",
    "ZebData": "poser._loader",
    "Animation": "poser.animation",
    # New API
    "PoseR": "poser.api",
    "read_coords": "poser.core.io",
    "read_dlc": "poser.core.io",
    "read_sleap": "poser.core.io",
    "save_to_h5": "poser.core.io",
    "orthogonal_variance": "poser.core.bout_detection",
    "egocentric_variance": "poser.core.bout_detection",
    "manual_bout": "poser.core.bout_detection",
    "preprocess_bouts": "poser.core.preprocessing",
    "PoseDataset": "poser.core.dataset",
    "SessionManager": "poser.core.session",
    "BatchJob": "poser.core.batch",
    "get_skeleton": "poser.skeletons.registry",
    "list_skeletons": "poser.skeletons.registry",
    "load_model": "poser.models.registry",
    "list_models": "poser.models.registry",
    "register_model": "poser.models.registry",
    "TrainingConfig": "poser.training.config",
    "PoseRTrainer": "poser.training.trainer",
}
_SUBMODULES = {"animation", "api", "core", "models", "skeletons", "training"}

__all__ = list(_MODULE_OF)


def __getattr__(name: str) -> object:
    """Import a public name or a submodule at its first use."""
    if name in _MODULE_OF:
        return getattr(import_module(_MODULE_OF[name]), name)
    if name in _SUBMODULES:
        return import_module(f"poser.{name}")
    raise AttributeError(f"module 'poser' has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the names that are not imported yet too, so that Tab completion offers them."""
    return sorted({*globals(), *__all__, *_SUBMODULES})

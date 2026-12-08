"""Load the first_window_handoff copy of the op package (swa_fw/) as a top-level package, without touching the real op."""
import importlib.util
import sys
from pathlib import Path

_PKG = Path(__file__).parent / "swa_fw"


def load(name="swa_fw", pkg=_PKG):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_graduated():
    """The clean, unconditional version of the recommended variant (graduated/: the real op's files + the diff)."""
    return load("swa_fw_grad", Path(__file__).parent / "graduated")

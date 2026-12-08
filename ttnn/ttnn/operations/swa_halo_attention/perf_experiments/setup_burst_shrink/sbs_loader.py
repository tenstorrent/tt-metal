"""Load a copy of the swa_halo_attention package from this experiment dir without touching the real op.
env SBS_PKG: 'swa_base' (pristine copy of the op at 9f272e4, the baseline) or 'swa_sbs' (candidate, default).
env SBS_VARIANT (swa_sbs only): comma list of switches, e.g. 'mcast', 'col0', 'mcast,col0' (see the descriptor)."""
import importlib.util
import os
import sys
from pathlib import Path


def load():
    name = os.environ.get("SBS_PKG", "swa_sbs")
    if name in sys.modules:
        return sys.modules[name]
    pkg = Path(__file__).parent / name
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

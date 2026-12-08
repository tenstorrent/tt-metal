"""Load the startup_critical_first copy of the op package (swa_scf/) as a package, without touching the real op.
Variant via env SCF_VARIANT: '' = baseline (identical to the op at 74e5623), 'a' = constants in L1, 'b' = critical-first
order, 'ab' = both."""
import importlib.util
import sys
from pathlib import Path

_PKG = Path(__file__).parent / "swa_scf"


def load():
    name = "swa_scf"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _PKG / "__init__.py", submodule_search_locations=[str(_PKG)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

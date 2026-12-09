"""Load the experiment copies of matmul_reduce_scatter by file path (base_op = unmodified op + temp zones,
cand_op = the candidate)."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).parent


def load(variant):
    name = f"fg_{variant}"
    if name in sys.modules:
        return sys.modules[name]
    pkg = HERE / variant
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

"""rm_faster_movers bench: the campaign case bench (generated/meta/gen_typecast/bench/bench_cases.py) with the op's
kernel directory swapped for ./kernels (in-process monkeypatch of gen_typecast_program_descriptor.KERNEL_DIR; the
op's files are untouched). RMF_DEFS=a,b,c adds defines RMF_A, RMF_B, ... to every kernel (variant selection).
RMF_OP=1 runs the op's own kernels (baseline sanity)."""
import importlib.util
import os
from pathlib import Path

import rmf_patch  # noqa: F401  (applies the patch)

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[5]
_spec = importlib.util.spec_from_file_location(
    "gen_bench_cases", _ROOT / "generated/meta/gen_typecast/bench/bench_cases.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

pytestmark = _mod.pytestmark
test_bench = _mod.test_bench

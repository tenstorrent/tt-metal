"""lean_pack_compute bench: the campaign case bench (generated/meta/gen_typecast/bench/bench_cases.py)
with the op's kernel directory swapped for kernels_<LPC_VARIANT>/ of this experiment dir (in-process
monkeypatch of gen_typecast_program_descriptor.KERNEL_DIR; the op's files are untouched).
LPC_VARIANT unset or 'op' = the op's own kernels."""
import importlib.util
import os
from pathlib import Path

from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as _pd

_HERE = Path(__file__).resolve().parent
_V = os.environ.get("LPC_VARIANT", "op")
if _V not in ("op", "stock"):
    _kd = _HERE / f"kernels_{_V}"
    assert _kd.is_dir(), _kd
    _pd.KERNEL_DIR = _kd

print(f"LPC_VARIANT={_V} KERNEL_DIR={_pd.KERNEL_DIR}")

_ROOT = _HERE.parents[5]
_spec = importlib.util.spec_from_file_location(
    "gen_bench_cases", _ROOT / "generated/meta/gen_typecast/bench/bench_cases.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

pytestmark = _mod.pytestmark
test_bench = _mod.test_bench

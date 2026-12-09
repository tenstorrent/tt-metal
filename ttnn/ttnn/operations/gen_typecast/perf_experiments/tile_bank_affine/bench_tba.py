"""Run generated/meta/gen_typecast/bench/bench_cases.py::test_bench with the op's program-descriptor factory
swapped for bank_affine_pd.create_program_descriptor (TBA_VARIANT selects the variant; base = real op)."""
import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(Path(__file__).parent))
import bank_affine_pd  # noqa: E402

_op = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")  # the module, not the function

assert hasattr(_op, "_PROGRAM_CACHE")
_op.create_program_descriptor = bank_affine_pd.create_program_descriptor
print(f"TBA_VARIANT={bank_affine_pd.VARIANT}", flush=True)

_spec = importlib.util.spec_from_file_location(
    "gen_bench_cases", ROOT / "generated/meta/gen_typecast/bench/bench_cases.py"
)
_bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bc)
test_bench = _bc.test_bench
pytestmark = _bc.pytestmark

# Shim for perf_experiments/r7_noc_split/test_r7_split.py (pytest cannot collect a test inside the ttnn package tree).
import importlib.util
from pathlib import Path

_p = (
    Path(__file__).resolve().parents[6]
    / "ttnn/ttnn/operations/g6_to_layout/perf_experiments/r7_noc_split/test_r7_split.py"
)
_s = importlib.util.spec_from_file_location("r7_noc_split_impl", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
test_r7 = _m.test_r7
pytestmark = _m.pytestmark

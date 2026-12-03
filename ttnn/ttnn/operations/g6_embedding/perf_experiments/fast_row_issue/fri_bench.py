"""fast_row_issue bench: runs generated/meta/g6_embedding/bench/bench_cases.py::test_bench with the op's
kernels redirected to this experiment dir's kernels/ and the reader variant chosen by FRI_VARIANT
(compiled in as the define FRI_VARIANT=<n>). Nothing in the op tree changes.
    FRI_VARIANT=0  baseline (the op's current reader, verbatim code path)
"""
import importlib.util
import os
from pathlib import Path

import ttnn.operations.g6_embedding.g6_embedding_program_descriptor as _desc

_HERE = Path(os.environ["FRI_DIR"]).resolve()
_desc.KERNEL_DIR = _HERE / "kernels"
_desc.ZONE_DEFINES = list(_desc.ZONE_DEFINES) + [("FRI_VARIANT", os.environ.get("FRI_VARIANT", "0"))]

_ROOT = Path(__file__).resolve().parents[4]  # run from generated/meta/g6_embedding/fast_row_issue/
_spec = importlib.util.spec_from_file_location(
    "g6_bench_cases", _ROOT / "generated/meta/g6_embedding/bench/bench_cases.py"
)
_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bench)

pytestmark = _bench.pytestmark
test_bench = _bench.test_bench

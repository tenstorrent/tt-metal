# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""row_bank_stagger: the op's own unit tests, run with this experiment's program descriptor and kernels.

The row reader (R5/R6) and the row writer (R1/R3/R4) issue each tile-row's rows from a per-core start row
and wrap. Correctness gate: every unit test of the op that reaches those kernels (all 65536 bf16 patterns
both directions, DRAM and L1, ragged and H=1; RM->TILE bf16/bf8b; bf8b TILE->RM interleaved and sharded,
NaN rewrite included; phase-0 cases), with the stagger modes from the environment:

    RBS_READS=2 RBS_WRITES=2 RBS_DRAM_ONLY=1 scripts/run_safe_pytest.sh --run-all \
        ttnn/ttnn/operations/g6_to_layout/perf_experiments/row_bank_stagger/test_stagger_correctness.py --import-mode=prepend
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
op_mod = importlib.import_module("ttnn.operations.g6_to_layout.g6_to_layout")

_spec = importlib.util.spec_from_file_location("g6_rbs_pd", HERE / "g6_to_layout_program_descriptor.py")
pd = importlib.util.module_from_spec(_spec)
sys.modules["g6_rbs_pd"] = pd
_spec.loader.exec_module(pd)

READS = int(os.environ.get("RBS_READS", "3"))
WRITES = int(os.environ.get("RBS_WRITES", "3"))
DRAM_ONLY = os.environ.get("RBS_DRAM_ONLY", "0") == "1"


@pytest.fixture(autouse=True)
def _stagger_variant(monkeypatch):
    monkeypatch.setattr(pd, "ROW_STAGGER_READS", READS)
    monkeypatch.setattr(pd, "ROW_STAGGER_WRITES", WRITES)
    monkeypatch.setattr(pd, "ROW_STAGGER_DRAM_ONLY", DRAM_ONLY)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    yield
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()


from tests.ttnn.unit_tests.operations.g6_to_layout.test_g6_to_layout_all_bf16_patterns import (  # noqa: E402,F401
    test_all_bf16_patterns,
)
from tests.ttnn.unit_tests.operations.g6_to_layout.test_g6_to_layout_row_major_to_tile import (  # noqa: E402,F401
    test_row_major_to_tile_bf16,
    test_row_major_to_tile_bf8b,
    test_row_major_to_tile_special_bit_patterns,
)
from tests.ttnn.unit_tests.operations.g6_to_layout.test_g6_to_layout_bf8b_sharded import (  # noqa: E402,F401
    test_bf8b_special_bit_patterns,
    test_bf8b_to_row_major,
)
from tests.ttnn.unit_tests.operations.g6_to_layout.test_g6_to_layout import (  # noqa: E402,F401
    test_g6_to_layout,
    test_input_padding_never_reaches_output,
    test_special_bit_patterns,
)

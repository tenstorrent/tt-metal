# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""live_rows_untilize: the op's golden suite (eval/golden_tests/g6_to_layout/test_golden.py and
test_regression.py) run on the variant program descriptor of this folder, with the knobs named in $LR_KNOBS
(comma list of rows, faces, once, fast) set True, or with LR_KNOBS=graduate the graduate/ kernel folder.

Run from the tt-metal root:
    LR_KNOBS=rows scripts/run_safe_pytest.sh --run-all --precompile \\
        ttnn/ttnn/operations/g6_to_layout/perf_experiments/live_rows_untilize/test_lr_golden.py --import-mode=prepend
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KNOBS = [k.strip() for k in os.environ.get("LR_KNOBS", "rows").split(",") if k.strip()]

op_mod = importlib.import_module("ttnn.operations.g6_to_layout.g6_to_layout")
_spec = importlib.util.spec_from_file_location("lr_variant_pd_golden", HERE / "lr_program_descriptor.py")
lr_pd = importlib.util.module_from_spec(_spec)
sys.modules["lr_variant_pd_golden"] = lr_pd
_spec.loader.exec_module(lr_pd)

from eval.golden_tests.g6_to_layout.test_golden import test_op, test_op_loose  # noqa: E402,F401
from eval.golden_tests.g6_to_layout.test_regression import (  # noqa: E402,F401
    test_repeat_bit_identity,
    test_row_wider_than_a_core,
)

pytestmark = pytest.mark.use_module_device


@pytest.fixture(autouse=True)
def _variant(monkeypatch):
    for knob in KNOBS:
        if knob == "graduate":
            monkeypatch.setattr(lr_pd, "KERNEL_SUBDIR", "graduate")
        else:
            monkeypatch.setattr(lr_pd, f"LIVE_{knob.upper()}", True)
    monkeypatch.setattr(op_mod, "G6ToLayoutProgram", lr_pd.G6ToLayoutProgram)
    monkeypatch.setattr(op_mod, "compute_plan", lr_pd.compute_plan)
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    yield
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()

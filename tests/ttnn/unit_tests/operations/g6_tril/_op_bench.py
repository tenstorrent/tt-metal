# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time bench for g6_tril (run with scripts/run_safe_pytest.sh --profile --no-py-zones).

Production cases larger than 32 tiles only (BB-22, perf_rules): c1 (perf-flagged), c4, c2. Three
calls each; read DEVICE KERNEL DURATION [ns] from the per-op CSV. Measurement only — correctness
lives in test_g6_tril.py.
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_tril import g6_tril, g6_tril_plan

CASES = {
    "c1": ((1, 1, 512, 512), 0),
    "c4": ((1, 1, 512, 512), -1),
    "c2": ((1, 1, 2048, 2048), 0),
}


def _apply_knobs():
    """G6_KNOBS="MASK_SPLIT=1,READER_ZERO_PCT=50": plan-knob overrides for A/B runs (ints / bools)."""
    import ttnn.operations.g6_tril.g6_tril_program_descriptor as pd

    for item in filter(None, os.environ.get("G6_KNOBS", "").split(",")):
        name, value = item.split("=")
        old = getattr(pd, name)
        setattr(pd, name, type(old)(int(value)) if isinstance(old, (bool, int)) else value)
    pd.compute_plan.cache_clear()


@pytest.mark.parametrize("case", list(CASES))
def test_bench(device, case):
    _apply_knobs()
    shape, d = CASES[case]
    x = ttnn.from_torch(
        torch.randn(shape).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    for _ in range(int(os.environ.get("G6_BENCH_CALLS", "3"))):  # median over more calls on noisy shapes
        g6_tril(x, d)
    ttnn.synchronize_device(device)
    plan = g6_tril_plan(x, d)
    print(f"PLAN {case}: {plan.regime} cores={plan.num_cores} block_tiles={plan.block_tiles} depth={plan.input_depth}")

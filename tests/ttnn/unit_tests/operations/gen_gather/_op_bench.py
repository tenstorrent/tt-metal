# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time bench for gen_gather (run with scripts/run_safe_pytest.sh --profile --no-py-zones).

Production cases only (BB-22). float32 c3 is dispatched through the plan + descriptor directly
while float32 is outside SUPPORTED, so its device time is known before the refinement lands.
Measurement only — correctness lives in test_gen_gather.py.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_gather import gen_gather_plan
from ttnn.operations.gen_gather.gen_gather_program_descriptor import compute_plan, create_program_descriptor

CASES = {
    "c1_bf16": (((1, 1, 32, 2048), (1, 1, 32, 64)), ttnn.bfloat16, torch.bfloat16),
    "c2_bf16": (((1, 1, 32, 32768), (1, 1, 32, 128)), ttnn.bfloat16, torch.bfloat16),
    "c3shape_bf16": (((1, 1, 1024, 256), (1, 1, 1024, 256)), ttnn.bfloat16, torch.bfloat16),
    "c3_fp32": (((1, 1, 1024, 256), (1, 1, 1024, 256)), ttnn.float32, torch.float32),
}


@pytest.mark.parametrize("case", list(CASES))
def test_bench(device, case):
    (xs, ks), dt, tdt = CASES[case]
    x = ttnn.from_torch(torch.randn(xs).to(tdt), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    idx = ttnn.from_torch(
        torch.randint(0, xs[-1], ks, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device
    )
    plan = gen_gather_plan(x, 3, idx)
    for _ in range(3):
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(ks)), dt, ttnn.TILE_LAYOUT, device, x.memory_config())
        ttnn.generic_op([x, idx, out], create_program_descriptor(plan, x, idx, out))
    ttnn.synchronize_device(device)
    print(
        f"PLAN {case}: {plan.regime} R={plan.rows_per_group} Q={plan.row_quantum} spb={plan.segments_per_block} cores={plan.num_cores}"
    )


@pytest.mark.parametrize("first_group_rows", [2, 4, 16])
@pytest.mark.parametrize("rows_per_group", [4, 8, 16])
@pytest.mark.parametrize("case", ["c3shape_bf16", "c3_fp32"])
def test_bench_row_group(device, case, rows_per_group, first_group_rows):
    """Regime B block-extent sweep at the auto work quantum (Refinement 2 knob co-tuning)."""
    (xs, ks), dt, tdt = CASES[case]
    x = ttnn.from_torch(torch.randn(xs).to(tdt), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    idx = ttnn.from_torch(
        torch.randint(0, xs[-1], ks, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device
    )
    auto = gen_gather_plan(x, 3, idx)
    plan = compute_plan(
        xs,
        ks,
        auto.elem_bytes,
        auto.grid,
        auto.window_bytes,
        rows_per_group=rows_per_group,
        first_group_rows=first_group_rows,
    )
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(ks)), dt, ttnn.TILE_LAYOUT, device, x.memory_config())
    ttnn.generic_op([x, idx, out], create_program_descriptor(plan, x, idx, out))
    ttnn.synchronize_device(device)
    print(
        f"PLAN {case}: R={plan.rows_per_group} Q={plan.row_quantum} F={plan.first_group_rows} units={plan.total_units} depth={plan.x_rows_depth}"
    )


SPLITS = [(0, 0), (8, 0), (4, 4), (3, 4), (2, 4), (3, 3), (4, 3), (2, 5), (3, 5), (1, 5)]


@pytest.mark.parametrize("split", SPLITS, ids=[f"rd{a}_tr{b}" for a, b in SPLITS])
@pytest.mark.parametrize("rows_per_group", [4, 8, 16])
@pytest.mark.parametrize("case", ["c3shape_bf16", "c3_fp32"])
def test_bench_select_split(device, case, rows_per_group, split):
    """Regime B select split (Refinement 3): (reader slots, per-TRISC slots) x block extent sweep
    (16 slots/group at R <= 16; the writer takes the rest)."""
    reader_select_slots, trisc_select_slots = split
    (xs, ks), dt, tdt = CASES[case]
    x = ttnn.from_torch(torch.randn(xs).to(tdt), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    idx = ttnn.from_torch(
        torch.randint(0, xs[-1], ks, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device
    )
    auto = gen_gather_plan(x, 3, idx)
    plan = compute_plan(
        xs,
        ks,
        auto.elem_bytes,
        auto.grid,
        auto.window_bytes,
        rows_per_group=rows_per_group,
        reader_select_slots=reader_select_slots,
        trisc_select_slots=trisc_select_slots,
    )
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(ks)), dt, ttnn.TILE_LAYOUT, device, x.memory_config())
    ttnn.generic_op([x, idx, out], create_program_descriptor(plan, x, idx, out))
    ttnn.synchronize_device(device)

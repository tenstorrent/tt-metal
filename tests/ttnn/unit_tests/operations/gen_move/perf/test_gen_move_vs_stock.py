# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 A/B: device kernel time of gen_move vs stock ttnn.move, same session.

    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/gen_move/perf/test_gen_move_vs_stock.py
    python3 tests/ttnn/unit_tests/operations/gen_move/perf/gen_move_vs_stock_report.py <ops_perf_results.csv>

Every case runs REPS stock calls then REPS gen_move calls (fresh input each call, the same
allocator setup, so both sides move the same d). The call order is written to
generated/gen_move_vs_stock_labels.json; the report pairs it with the profiler CSV rows
(MoveDeviceOperation = stock, GenericOpDeviceOperation = gen_move) and prints medians.
"""

import json
import os

import pytest
import torch
import ttnn

from ttnn.operations.gen_move import gen_move
from ttnn.operations.gen_move import gen_move_program_descriptor as _pd

# Knob sweep hook: G6_MOVE_KNOBS="STAGE_SLOT_BYTES=4096,MIN_SEG_BYTES=4096" overrides module knobs
# (all knobs are in the op's Python cache key, so a sweep never reuses a stale program).
for _kv in filter(None, os.environ.get("G6_MOVE_KNOBS", "").split(",")):
    _k, _v = _kv.split("=")
    assert hasattr(_pd, _k), f"unknown knob {_k}"
    setattr(_pd, _k, int(_v))

REPS = 11
LABELS = []
LABEL_FILE = os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated", "gen_move_vs_stock_labels.json")

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _sh(layout, shard_hw, grid_end):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, list(shard_hw), ttnn.ShardOrientation.ROW_MAJOR)
    )


C1_BS = _sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (256, 32), (7, 7))
HS_1K = _sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (128, 1024), (7, 0))
BS_1K = _sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (128, 128), (7, 7))

# name: (shape, dtype, mc, hole (shape, mc) or None, out memory_config or None)
CASES = {
    "intimg_OFT32_bf16": ((1, 12, 40, 256), ttnn.bfloat16, DRAM, ((1, 12, 40, 256), DRAM), None),
    "intimg_OFT16_fp32": ((1, 24, 80, 256), ttnn.float32, DRAM, ((1, 24, 80, 256), DRAM), None),
    "dram_1k_bf16_dsmall": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, ((1, 1, 32, 32), DRAM), None),
    "dram_1k_bf16_disjoint": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, ((1, 1, 1024, 1024), DRAM), None),
    "dram_small_bf16": ((2, 3, 40, 64), ttnn.bfloat16, DRAM, ((1, 1, 32, 32), DRAM), None),
    "dram_1k_rm_bf16": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, ((1, 1, 32, 32), DRAM), "rm"),
    "l1_1k_bf16_dsmall": ((1, 1, 1024, 1024), ttnn.bfloat16, L1, ((1, 1, 32, 32), L1), None),
    "l1_1k_bf16_disjoint": ((1, 1, 1024, 1024), ttnn.bfloat16, L1, ((1, 1, 1024, 1024), L1), None),
    "l1_small_bf16": ((2, 3, 40, 64), ttnn.bfloat16, L1, ((1, 1, 32, 32), L1), None),
    "l1_hs_1k_bf16": ((1, 1, 1024, 1024), ttnn.bfloat16, HS_1K, ((1, 1, 64, 64), L1), None),
    "c1_bs_bf8b_above_half": ((1, 1, 2048, 256), ttnn.bfloat8_b, C1_BS, ((1, 1, 1024, 256), "half"), None),
    "relayout_dram_to_l1": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, None, L1),
    "relayout_l1_to_dram": ((1, 1, 1024, 1024), ttnn.bfloat16, L1, None, DRAM),
    "relayout_dram_to_bs": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, None, BS_1K),
    "relayout_l1_to_hs": ((1, 1, 1024, 1024), ttnn.bfloat16, L1, None, HS_1K),
    "relayout_dram_to_hs": ((1, 1, 1024, 1024), ttnn.bfloat16, DRAM, None, HS_1K),
    "relayout_l1_to_bs_overlap": ((1, 1, 1024, 1024), ttnn.bfloat16, L1, None, BS_1K),
}


def _one(device, fn, shape, dtype, mc, hole, out_mc, layout):
    h = None
    if hole is not None:
        hshape, hmc = hole
        if hmc == "half":  # production "above_half": half-size block-sharded neighbour above x
            hmc = _sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (128, 32), (7, 7))
        h = ttnn.from_torch(
            torch.zeros(hshape),
            dtype=dtype if hmc == mc else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=hmc,
        )
    x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=layout, device=device, memory_config=mc)
    if h is not None:
        ttnn.deallocate(h)
    out = fn(x) if out_mc is None else fn(x, memory_config=out_mc)
    ttnn.synchronize_device(device)
    ttnn.deallocate(out)


_ONLY = [c for c in os.environ.get("G6_MOVE_CASES", "").split(",") if c]


@pytest.mark.parametrize("case", _ONLY or list(CASES))
def test_vs_stock(device, case):
    shape, dtype, mc, hole, out_mc = CASES[case]
    layout = ttnn.TILE_LAYOUT
    if out_mc == "rm":
        layout, out_mc = ttnn.ROW_MAJOR_LAYOUT, None
    # warm both (compile, program cache)
    _one(device, ttnn.move, shape, dtype, mc, hole, out_mc, layout)
    _one(device, gen_move, shape, dtype, mc, hole, out_mc, layout)
    LABELS.append([case, "warm_stock"])
    LABELS.append([case, "warm_g6"])
    for side, fn in (("stock", ttnn.move), ("g6", gen_move)):
        for _ in range(REPS):
            _one(device, fn, shape, dtype, mc, hole, out_mc, layout)
            LABELS.append([case, side])
    os.makedirs(os.path.dirname(LABEL_FILE), exist_ok=True)
    with open(LABEL_FILE, "w") as f:
        json.dump(LABELS, f)

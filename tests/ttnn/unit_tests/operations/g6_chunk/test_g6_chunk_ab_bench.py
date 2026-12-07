# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 A/B: device kernel time of g6_chunk vs stock ttnn.chunk, one case per regime x
layout x placement. Run under

    scripts/run_safe_pytest.sh --profile --no-py-zones tests/.../test_g6_chunk_ab_bench.py

Each case emits signposts "<case>|stock" and "<case>|g6" before N_CALLS calls of each op; the
ops between two signposts belong to that (case, op). Summarize the CSV with
    python tests/ttnn/unit_tests/operations/g6_chunk/ab_summary.py <ops_perf_results.csv>
(per call: sum of the device kernel durations of its ops; median over the N_CALLS calls).
Correctness is asserted only in test_g6_chunk_ttnn_calls.py; this file measures.
"""

import pytest
import torch
import ttnn

from tracy import signpost
from ttnn.operations.g6_chunk import g6_chunk

N_CALLS = 11


def _sharded_h(shape, cores):
    h = shape[0] // cores
    return ttnn.create_sharded_memory_config(
        (h, shape[1]),
        ttnn.CoreGrid(y=1, x=cores),
        ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


T, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
CASES = {
    # page_route
    "c1_tile_w": ((1, 1, 512, 18432), ttnn.bfloat16, T, DRAM, 2, -1),
    "c3_tile_w": ((1, 1, 32, 2560), ttnn.bfloat16, T, DRAM, 2, -1),
    "tile_batch_r5": ((4, 3, 2, 256, 512), ttnn.bfloat16, T, DRAM, 3, 1),
    "tile_fp32_l1_h": ((1, 1, 1024, 1024), ttnn.float32, T, L1, 4, -2),
    "rm_batch": ((8, 512, 1024), ttnn.bfloat16, RM, DRAM, 2, 1),
    "tile_hsharded_w": ((1024, 512), ttnn.bfloat16, T, _sharded_h((1024, 512), 8), 2, -1),
    # tile_shift
    "shift_tile_w": ((1, 1, 512, 18432), ttnn.bfloat16, T, DRAM, 5, -1),
    "shift_tile_h": ((1, 1, 1000, 4096), ttnn.bfloat16, T, DRAM, 3, -2),
    "shift_bfp8_w": ((1, 1, 512, 4096), ttnn.bfloat8_b, T, DRAM, 3, -1),
    "shift_bf16_w_same": ((1, 1, 512, 4096), ttnn.bfloat16, T, DRAM, 3, -1),
    "shift_fp32_w_small": ((64, 100), ttnn.float32, T, DRAM, 3, -1),
    # row_split
    "rows_aligned": ((1, 1, 512, 18432), ttnn.bfloat16, RM, DRAM, 2, -1),
    "rows_gather": ((1, 1, 512, 18432), ttnn.bfloat16, RM, DRAM, 5, -1),
    "rows_fp32_l1_tiny": ((2, 3, 4, 4, 2), ttnn.float32, RM, L1, 5, 3),
    "rows_rank1": ((50,), ttnn.float32, RM, L1, 7, 0),
    # Refinement 2b: seg (rows above the L1 staging budget) and P > 256 pieces
    "seg_rows_split": ((2, 400000), ttnn.bfloat16, RM, DRAM, 2, -1),
    "seg_rows_batch": ((4, 400000), ttnn.bfloat16, RM, DRAM, 2, 0),
    "seg_rows_misaligned": ((2, 400001), ttnn.bfloat16, RM, DRAM, 3, -1),
    "many_tile_w300": ((32, 32 * 300), ttnn.bfloat16, T, DRAM, 300, -1),
    "many_shift_w300": ((32, 16 * 300), ttnn.bfloat16, T, DRAM, 300, -1),
    "many_rm_batch300": ((300, 2048), ttnn.bfloat16, RM, DRAM, 300, 0),
    "many_rows_split300": ((64, 600), ttnn.bfloat16, RM, DRAM, 300, -1),
}
# Calls per side; stock launches one op per piece, so many-piece cases take fewer calls to stay
# inside the profiler's per-run op buffer.
N_CALLS_OF = {k: 1 for k in CASES if k.startswith("many_")}


@pytest.mark.parametrize("case", list(CASES))
def test_ab(device, case):
    shape, dtype, layout, mem, chunks, dim = CASES[case]
    n_calls = N_CALLS_OF.get(case, N_CALLS)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    ttnn.chunk(x_tt, chunks, dim)  # warm both program caches outside the measured window
    g6_chunk(x_tt, chunks, dim)
    ttnn.synchronize_device(device)
    signpost(f"{case}#{n_calls}|stock")
    for _ in range(n_calls):
        ttnn.chunk(x_tt, chunks, dim)
    ttnn.synchronize_device(device)
    signpost(f"{case}#{n_calls}|g6")
    for _ in range(n_calls):
        g6_chunk(x_tt, chunks, dim)
    ttnn.synchronize_device(device)
    signpost(f"{case}#{n_calls}|end")

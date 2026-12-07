# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5 A/B: g6_ones vs stock ttnn.ones, device kernel time per call.

Run with `scripts/run_safe_pytest.sh --profile --no-py-zones` and parse the CSV with
ttnn/ttnn/operations/g6_ones/perf_experiments/r5_stock_ab/parse_ab.py. Per case: N op calls,
then N stock calls (same session), in CASES order; one representative per kernel path x layout
x placement, plus the golden cases.
"""

import ttnn
from ttnn.operations.g6_ones import g6_ones

N = 11


def _cases():
    l1_hs = ttnn.create_sharded_memory_config((2048, 256), ttnn.CoreGrid(x=8, y=8), ttnn.ShardStrategy.HEIGHT)
    dram_ws = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
            [1024, 128],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    D, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    return [
        ("c1_bf16_tile_dram", (1, 1, 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, D),
        ("c2_bf16_tile_dram", (1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT, D),
        ("c3_fp32_tile_dram", (1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT, D),
        ("c4_u32_rm_dram", (1, 1, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, D),
        ("bf16_tile_l1", (1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT, L1),
        ("bfp8_tile_dram", (1, 512, 3072), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, D),
        ("bfp4_tile_l1", (1, 512, 3072), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, L1),
        ("bf16_rm_dram_1024", (1024, 1024), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, D),
        ("u8_rm_l1_1024", (1024, 1024), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, L1),
        ("i32_tile_dram_1024", (1024, 1024), ttnn.int32, ttnn.TILE_LAYOUT, D),
        ("bf16_tile_l1_hs_64c", (2048, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, l1_hs),
        ("bf16_tile_dram_ws_8b", (1024, 1024), ttnn.bfloat16, ttnn.TILE_LAYOUT, dram_ws),
    ]


def test_ab(device):
    for name, shape, dtype, layout, mc in _cases():
        for fn in (g6_ones, ttnn.ones):
            for _ in range(N):
                out = fn(shape, dtype=dtype, layout=layout, device=device, memory_config=mc)
                ttnn.synchronize_device(device)
                ttnn.deallocate(out)
        print(f"AB_CASE {name}")

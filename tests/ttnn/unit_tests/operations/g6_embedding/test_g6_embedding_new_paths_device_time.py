# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: device kernel time of the new call forms, g6_embedding vs ttnn.embedding on the same inputs.

Run under `scripts/run_safe_pytest.sh --profile --no-py-zones`. Each case calls g6_embedding twice, then
ttnn.embedding twice (rows in that order in the CSV). Results are checked equal; no time is asserted.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_embedding import g6_embedding

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _ws(nx, ny, shape):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


CASES = [
    pytest.param((9, 512), 30522, 4096, {}, {"layout": RM}, id="rm_result_9x512_d4096"),
    pytest.param((8, 256), 512, 768, {"index_layout": TILE}, {"layout": RM}, id="tile_index_rm_result_8x256_d768"),
    pytest.param(
        (1, 2048), 32768, 16384, {"index_dtype": ttnn.bfloat16}, {"layout": TILE}, id="bf16_index_1x2048_d16384"
    ),
    pytest.param(
        (10, 96), 128256, 2048, {}, {"layout": TILE, "memory_config": _ws(8, 4, (960, 64))}, id="ws_result_10x96_d2048"
    ),
    pytest.param((2, 4736), 4096, 1344, {}, {"layout": TILE, "runtime_rows": True}, id="runtime_rows_2x4736_d1344"),
    pytest.param((1, 4096), 1184, 96, {"weight_layout": TILE}, {"layout": TILE}, id="tile_table_1x4096_d96"),
    pytest.param((1, 64), 256, 8224, {}, {"layout": TILE}, id="d8224_1x64"),
    # Refinement 5: the call form of ttnn's test_embedding_fused_dynamic_table_rows_flat_cache[tile_table-*] at
    # its warm point (148 * 32 * 8 table rows). Stock runs it as two programs (untilize + embedding).
    pytest.param(
        (1, 4096), 37888, 96, {"weight_layout": TILE}, {"layout": TILE, "runtime_rows": True}, id="h3_tile_table_d96"
    ),
    pytest.param(
        (1, 4096), 37888, 32, {"weight_layout": TILE}, {"layout": TILE, "runtime_rows": True}, id="h3_tile_table_d32"
    ),
]


@pytest.mark.parametrize("index_shape, V, D, input_kwargs, call_kwargs", CASES)
def test_new_path_device_time(device, index_shape, V, D, input_kwargs, call_kwargs):
    torch.manual_seed(0)
    index_dtype = input_kwargs.get("index_dtype", ttnn.uint32)
    torch_index = torch.randint(0, V, index_shape)
    if index_dtype == ttnn.bfloat16:
        torch_index = torch_index.to(torch.bfloat16).to(torch.int64)
        torch_index[torch_index >= V] = 0
    host = torch_index.to(torch.bfloat16) if index_dtype == ttnn.bfloat16 else torch_index
    index = ttnn.from_torch(host, dtype=index_dtype, layout=input_kwargs.get("index_layout", RM), device=device)
    weight = ttnn.from_torch(
        torch.randn(V, D, dtype=torch.bfloat16), layout=input_kwargs.get("weight_layout", RM), device=device
    )
    results = []
    for op in (g6_embedding, ttnn.embedding):
        for _ in range(2):
            out = op(index, weight, **call_kwargs)
        results.append(ttnn.to_torch(out))
        ttnn.deallocate(out)
    assert torch.equal(results[0], results[1])

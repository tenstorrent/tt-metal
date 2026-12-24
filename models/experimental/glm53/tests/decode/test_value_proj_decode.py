# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``ttnn.experimental.deepseek.value_proj_decode`` at GLM-5.3's TP8 verify-step shapes: W_uv, o_proj and the all-reduce
in one program, against the exact float result and the three separate ops it replaces."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tt.common import TL, TPContext

HEADS, KV_LORA, VALUE_DIM, D, CORES = 8, 512, 256, 6144, 64


def l1_width_sharded(grid, shard):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR),
    )


@pytest.mark.parametrize("tokens", [2, 4])
def test_value_proj_decode(column, tokens):
    ctx = TPContext(column)
    dev, tp = ctx.device, ctx.tp
    size = dev.compute_with_storage_grid_size()
    grid = ttnn.num_cores_to_corerangeset(CORES, size, row_wise=True)
    a_grid = ttnn.num_cores_to_corerangeset(16, size, row_wise=True)
    torch.manual_seed(0)

    def put(t, dtype, mem, tile=None):
        return ttnn.from_torch(
            t, dtype=dtype, layout=TL, tile=tile, device=dev, memory_config=mem, mesh_mapper=ctx.shard(0)
        )

    host = lambda t: torch.stack([ttnn.to_torch(d).double() for d in ttnn.get_device_tensors(t)])
    w_uv = put(
        torch.randn(tp, 1, KV_LORA, HEADS * VALUE_DIM) * KV_LORA**-0.5,
        ttnn.bfloat8_b,
        l1_width_sharded(grid, [KV_LORA, HEADS * VALUE_DIM // CORES]),
    )
    w_o = put(
        torch.randn(tp, 1, HEADS * VALUE_DIM, D) * D**-0.5,
        ttnn.bfloat4_b,
        l1_width_sharded(grid, [HEADS * VALUE_DIM, D // CORES]),
    )
    uv, o = host(w_uv)[:, 0, 0], host(w_o)[:, 0, 0]
    uv = uv.reshape(tp, KV_LORA, HEADS, VALUE_DIM).transpose(1, 2)  # [tp, H, kv_lora, value_dim]
    tile = ttnn.Tile([tokens, 32])

    def inputs():
        return put(
            torch.randn(tp, HEADS, tokens, KV_LORA),
            ttnn.bfloat16,
            l1_width_sharded(a_grid, [HEADS * tokens, KV_LORA // 16]),
            tile,
        )

    merged = lambda x: ttnn.experimental.deepseek.value_proj_decode(x, w_uv, w_o, cluster_axis=ctx.axis, num_links=4)

    def separate(x):
        v = ttnn.experimental.matmul_decode(x, w_uv, dtype=ttnn.bfloat16, output_core_grid=grid)
        part = ttnn.experimental.matmul_decode(v, w_o, dtype=ttnn.bfloat16)
        return ttnn.experimental.deepseek.width_sharded_all_reduce(
            part, cluster_axis=ctx.axis, num_links=4, max_packet_bytes=2048
        )

    for step in range(5):  # both halves of the ping-pong scratch, more than once
        x = inputs()
        v = host(x)[:, 0] @ uv  # [tp, H, T, value_dim]
        want = (v.transpose(1, 2).reshape(tp, tokens, -1) @ o).sum(0)
        err = {}
        for name, fn in (("merged", merged), ("separate", separate)):
            got = host(fn(x))[:, 0, 0]
            assert all(torch.equal(got[0], c) for c in got), f"{name}: the chips' sums differ"
            err[name] = ((got[0] - want).norm() / want.norm()).item()
        print(f"PROF T={tokens} step {step}: error against the exact result {err}", flush=True)
        assert err["merged"] <= 1.1 * err["separate"]
    for name, fn in (("merged", merged), ("separate", separate)):
        print(f"PROF T={tokens} {name}: {traced_us(dev, lambda: ttnn.deallocate(fn(x))):.1f} us", flush=True)

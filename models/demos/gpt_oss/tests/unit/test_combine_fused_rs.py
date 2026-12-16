# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed prefill's combine fused with the ring reduce-scatter (tt/experts/combine/fused_rs.py, URX_FUSE_RS_MIN).

On a 1x4 Blackhole mesh (FABRIC_1D_RING), every device gets its own combine inputs (as in
test_combine_custom_op.py: a [rows, H] expert-output table with a NaN spare row, [C, k] row positions, router weights,
slot ids and a dispatch table). The fused op must match, bit for bit, the unfused path it replaces: the model's own
combine (op.post_combine_reduce) followed by batched_prefill.ring_reduce_scatter (ttnn.reduce_scatter on the ring,
the same ring kernels and summation order). It must also match an fp32 torch reference (sum over devices of each
device's combine, rows of device d's quarter), hit the program cache on a second call, and repeat bit for bit.
"""

import pytest
import torch

import ttnn

from ..test_factory import parametrize_mesh_with_fabric
from .test_combine_custom_op import H, TOP_K, _inputs, _pcc

RING = 4


@parametrize_mesh_with_fabric([(1, 4)])
@pytest.mark.parametrize("C", [4096, 16384], ids=["4096", "16384"])
def test_fused_combine_reduce_scatter(mesh_device, device_params, C):
    from models.demos.gpt_oss.tt.batched_prefill import ring_reduce_scatter
    from models.demos.gpt_oss.tt.experts.combine import fused_rs, post_combine_reduce

    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the routed prefill combine runs on Blackhole")
    axis, links = 1, 2
    hs = [_inputs(C, torch.Generator().manual_seed(C + 17 * d)) for d in range(RING)]
    spare = hs[0].spare
    assert all(h.spare == spare for h in hs)

    def shard(ts, dim, dtype):
        return ttnn.from_torch(
            torch.cat(ts, dim=dim),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=dim),
        )

    out_rm = shard([h.out_rm for h in hs], 0, ttnn.bfloat16)
    pos = shard([h.pos.to(torch.int32) for h in hs], 0, ttnn.uint32)
    w = shard([h.w for h in hs], 0, ttnn.bfloat16)
    idx = shard([h.ids.to(torch.int32).reshape(1, C, TOP_K) for h in hs], 1, ttnn.uint16)
    table = shard([h.table for h in hs], 0, ttnn.int32)

    def per_device(t):
        return [ttnn.to_torch(x).float().reshape(C // RING, H) for x in ttnn.get_device_tensors(t)]

    # unfused: the model's combine, then the ring reduce-scatter
    part = post_combine_reduce(
        out_rm,
        w,
        idx,
        table,
        expert_dim=1,
        output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        combine_row_index=pos,
        skip_row=spare,
    )
    unfused = ring_reduce_scatter(ttnn.reshape(part, (1, 1, C, H)), axis, links, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    want = per_device(unfused)

    fused = fused_rs.post_combine_reduce_rs(
        out_rm, w, idx, table, pos, skip_row=spare, cluster_axis=axis, num_links=links
    )
    assert list(fused.shape) == [1, 1, C // RING, H] and fused.dtype == ttnn.bfloat16
    got = per_device(fused)

    ref = sum(h.ref for h in hs)
    for d in range(RING):
        assert torch.isfinite(got[d]).all(), f"device {d}: NaN / Inf"
        rows = slice(d * C // RING, (d + 1) * C // RING)
        pcc = _pcc(ref[rows], got[d])
        assert pcc >= 0.999, f"device {d}: PCC {pcc} against the torch reference"
        assert torch.equal(got[d], want[d]), f"device {d}: differs from combine + ring_reduce_scatter"

    # second call: program cache hit (same addresses after the first call's frees), same bits
    before = (mesh_device.num_program_cache_entries(), len(fused_rs._PROGRAMS))
    again = fused_rs.post_combine_reduce_rs(
        out_rm, w, idx, table, pos, skip_row=spare, cluster_axis=axis, num_links=links
    )
    after = (mesh_device.num_program_cache_entries(), len(fused_rs._PROGRAMS))
    assert after == before, "a repeated call missed the program cache"
    for d, x in enumerate(per_device(again)):
        assert torch.equal(x, got[d]), f"device {d}: repeated call differs"
    for t in (part, unfused, fused, again, out_rm, pos, w, idx, table):
        ttnn.deallocate(t)

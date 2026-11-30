# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Scratch microbenchmark (not a test): the DFly2 chain's per-draft head + argmax variants on a TP4 submesh."""

import time

import pytest
import torch
import ttnn

from models.experimental.deepseek_v4_flash.tt.common import CCL_TOPOLOGY
from models.experimental.deepseek_v4_flash.tt.decode.attention import _tp_cluster_axis
from models.experimental.deepseek_v4_flash.tt.layers import Linear, LinearDecode
from models.experimental.deepseek_v41_flash.tt.decode.dspark import _decode_activation, _rows

D, V, TP = 4096, 129280, 4


def timed(device, fn, reps=50):
    fn()
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    fn()
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, tid)
    return 1e3 * (time.perf_counter() - t0) / reps


@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY, "trace_region_size": 64 << 20, "l1_small_size": 16384}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_bench_head(mesh_device):
    dev = mesh_device.create_submesh(ttnn.MeshShape(1, 4), ttnn.MeshCoordinate(0, 0))
    torch.manual_seed(0)
    w = torch.randn(V, D) * 0.02
    shard = ttnn.ShardTensorToMesh(dev, dim=-1)
    rep = ttnn.ReplicateTensorToMesh(dev)
    lin = Linear(w, dev, None, dtype=ttnn.bfloat4_b, mesh_mapper=shard)
    x = ttnn.from_torch(
        torch.randn(1, 1, 1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep
    )
    vl = V // TP
    offset = ttnn.from_torch(
        (torch.arange(TP) * vl).float().reshape(TP, 1, 1, 1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )
    cols = ttnn.from_torch(
        torch.arange(TP, dtype=torch.float32).reshape(1, 1, 1, TP),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        mesh_mapper=rep,
    )
    gather = dict(
        dim=3,
        cluster_axis=_tp_cluster_axis(dev),
        num_links=1,
        topology=CCL_TOPOLOGY,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    local = lin(x)

    def argmax_current(local):
        value = ttnn.typecast(ttnn.max(local, dim=-1, keepdim=True), ttnn.float32)
        idx = ttnn.argmax(ttnn.to_layout(local, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
        gid = ttnn.add(
            ttnn.typecast(ttnn.to_layout(ttnn.reshape(idx, [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32), offset
        )
        values = ttnn.all_gather(ttnn.reshape(value, [1, 1, 1, 1]), **gather)
        gids = ttnn.all_gather(gid, **gather)
        best = ttnn.argmax(ttnn.to_layout(values, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
        onehot = ttnn.eq(
            ttnn.typecast(ttnn.to_layout(ttnn.reshape(best, [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32), cols
        )
        tid = ttnn.sum(ttnn.multiply(onehot, gids), dim=-1, keepdim=True)
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(tid, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), [1, 1])

    def argmax_gather_all(local):
        full = ttnn.all_gather(local, **gather)
        return ttnn.argmax(ttnn.to_layout(full, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)

    inv_temp = ttnn.from_torch(
        torch.ones(1, 1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep
    )
    ioff = ttnn.from_torch(
        (torch.arange(TP, dtype=torch.int32) * vl).reshape(TP, 1, 1, 1),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )

    def cands(local, k=32, workers=64):
        return ttnn.experimental.deepseek.decode_sample_candidates(
            local, inv_temp, ioff, k=k, fill_value=-1e30, num_workers=workers
        )

    lead = ttnn.from_torch(
        -torch.arange(TP).float().reshape(TP, 1, 1, 1) * 2.0**-16,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )

    def argmax_cands(local):
        vals, idx = cands(local)
        v = ttnn.slice(ttnn.typecast(vals, ttnn.float32), [0, 0, 0, 0], [1, 1, 1, 1])
        i = ttnn.typecast(ttnn.to_layout(ttnn.slice(idx, [0, 0, 0, 0], [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32)
        pair = ttnn.concat([ttnn.add(v, lead), i], dim=-1)  # [1, 1, 1, 2]
        both = ttnn.all_gather(pair, **gather)  # [1, 1, 1, 2 TP]: v0 i0 v1 i1 ...
        both = ttnn.reshape(both, [1, 1, TP, 2])
        best = ttnn.argmax(
            ttnn.to_layout(ttnn.slice(both, [0, 0, 0, 0], [1, 1, TP, 1]), ttnn.ROW_MAJOR_LAYOUT), dim=-2, keepdim=True
        )
        return best, both

    from models.experimental.deepseek_v41_flash.tt.decode.dfly2 import HeadArgmax

    ha = HeadArgmax(dev, vl)
    bad = 0
    for trial in range(12):
        logits = torch.randn(1, 1, 1, V) * 3
        if trial >= 8:  # an exact tie across ranks
            a, b = sorted(torch.randperm(V)[:2].tolist())
            logits[..., a] = logits[..., b] = 40.0
        lt = ttnn.from_torch(logits, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=shard)
        got = [int(ttnn.to_torch(t).flatten()[0]) for t in ttnn.get_device_tensors(ha(lt))]
        ref = int(logits.bfloat16().float().flatten().argmax())
        print("ARGMAX", trial, got, ref)
        bad += any(g != ref for g in got)
    print("ARGMAX mismatches", bad)
    res = {}
    res["head_argmax_helper"] = timed(dev, lambda: ha(local))
    res["linear+helper"] = timed(dev, lambda: ha(lin(x)))
    try:
        vals, idx = cands(local)
        print("CANDS", vals.shape, vals.dtype, vals.layout, idx.shape, idx.dtype, idx.layout)
        res["cands_k32"] = timed(dev, lambda: cands(local))
        res["cands_k32_w128"] = timed(dev, lambda: cands(local, 32, 128))
        res["argmax_cands"] = timed(dev, lambda: argmax_cands(local))
    except Exception as e:
        print("CANDS failed", repr(e)[:800])
    res["linear"] = timed(dev, lambda: lin(x))
    res["argmax_rm_local"] = timed(
        dev, lambda: ttnn.argmax(ttnn.to_layout(local, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
    )
    res["to_rm_local"] = timed(dev, lambda: ttnn.to_layout(local, ttnn.ROW_MAJOR_LAYOUT))
    res["max_tile_local"] = timed(dev, lambda: ttnn.max(local, dim=-1, keepdim=True))
    res["argmax_current"] = timed(dev, lambda: argmax_current(local))
    res["argmax_gather_all"] = timed(dev, lambda: argmax_gather_all(local))
    res["linear+current"] = timed(dev, lambda: argmax_current(lin(x)))
    tiles = vl // 32
    for nb in (101, 80, 64, 40, 32):
        if tiles % nb == 0:
            break
    dec = LinearDecode(
        w.reshape(V, D),
        dev,
        None,
        dtype=ttnn.bfloat4_b,
        mesh_mapper=shard,
        K=D,
        N=vl,
        n_blocks=nb,
        rectangle_b_grid=False,
        use_rm_hs=True,
        dram_sharded_weight=True,
    )
    res[f"decode_head_nb{nb}"] = timed(dev, lambda: dec(_decode_activation(dec, x)))
    res["decode_head+rows"] = timed(dev, lambda: _rows(dec(_decode_activation(dec, x))))
    for k, v in res.items():
        print(f"BENCH {k}: {v * 1000:.1f} us")

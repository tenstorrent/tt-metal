# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measurement (not for merge): sparse_dispatch_2d at MAGI-2's shape on an 8x4 Galaxy (SP 8 rows x TP 4 columns).

A token is a (row, head) of width 256 (512 B). Its head's 256 experts live on its own TP column, 32 per SP chip, so a
row goes only along its column (Y): to the chips holding one of its top-6 experts, itself excluded. Times the dispatch
traced at several own-row counts S, and with only a prefix of the rows routed (the rest have route word 0): how soon a
first part of an expert-/chunk-ordered dispatch could be complete.
"""

import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sparse_dispatch_2d_inputs as inputs  # noqa: E402

mb = ttnn._ttnn.operations.experimental.moe_block

W = 256
TOP_K, EXPERTS_PER_HEAD = 6, 256
MESH = (8, 4)


def _params():
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = inputs.fabric_payload(W)
    return {
        "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        "fabric_router_config": router,
        "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        "trace_region_size": 50_000_000,
    }


def _route(R, C, S, wrap_x, wrap_y, gen, routed):
    """{(r, c): [1, 1, 1, 2 S] int32}: column-local masks (top-6 of 256 experts, 32 a SP chip), rows >= routed get 0;
    the order / link bits as inputs.route_words computes them. Also the destination count and Y link-hops."""
    epc = EXPERTS_PER_HEAD // R
    span = mb.span_entry
    out, dests, hops = {}, 0, 0
    for r in range(R):
        for c in range(C):
            ex = torch.rand(S, EXPERTS_PER_HEAD, generator=gen).argsort(dim=1)[:, :TOP_K] // epc  # SP rows
            words = []
            for t in range(S):
                rows = set(ex[t].tolist()) - {r}
                if t >= routed or not rows:
                    words += [0, 0]
                    continue
                rm = sum(1 << rr for rr in rows)
                m = sum(1 << (rr * C + c) for rr in rows)
                tie = (t * inputs.HASH & 0xFFFFFFFF) >> inputs.RING_TIE_BIT & 1
                ab = span(R, wrap_y, r, rm, tie)
                hops += inputs._links(ab)
                dests += len(rows)
                hsh = t * inputs.HASH & 0xFFFFFFFF
                order = (hsh >> inputs.ORDER_TIE_BIT) & 1  # hx == hy for a column-only mask: the head's tie bit
                link = (hsh >> inputs.LINK_BIT) & 1
                words += [inputs._i32(m), order << inputs.FLAG_ORDER_SHIFT | link << inputs.FLAG_LINK_SHIFT]
            out[(r, c)] = torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 2 * S)
    return out, dests, hops


def _to_mesh(per_chip, mesh_device, dtype):
    R, C = tuple(mesh_device.shape)
    stacked = torch.cat([per_chip[(i // C, i % C)].unsqueeze(0) for i in range(R * C)], dim=0)
    t = ttnn.from_torch(stacked, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh_device, dim=0))  # fmt: skip
    return ttnn.reshape(t, list(t.shape)[1:])


def _traced_us(mesh_device, fn, reps=4, runs=5):
    fn()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(reps):
        fn()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(runs):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    us = (time.time() - t0) * 1e6 / (runs * reps)
    ttnn.release_trace(mesh_device, tid)
    return us


@pytest.mark.parametrize("mesh_device, device_params", [pytest.param(MESH, _params(), id="8x4")],
                         indirect=True)  # fmt: skip
@pytest.mark.timeout(900)
def test_dispatch_magi(mesh_device):
    R, C = tuple(mesh_device.shape)
    N = R * C
    cases = [(512, 1.0), (1024, 1.0), (2016, 1.0), (2016, 0.5), (2016, 0.25), (2016, 0.125), (2016, 0.0)]
    for S, frac in cases:
        dims = mb.MoEModelDims(num_experts=8 * N, top_k=8, emb_dim=W, routed_expert_hidden_dim=2048)
        res = mb.MoEBlockResources(mesh_device, dims, mb.MoEBlockConfig(chunk_tokens=S * N))
        topo = res.topology
        gen = torch.Generator().manual_seed(S)
        route, dests, hops = _route(R, C, S, topo["wrap_x"], topo["wrap_y"], gen, int(S * frac))
        xin = inputs.xbuf_inputs(R, C, S, W, gen)
        xbuf = _to_mesh(xin, mesh_device, ttnn.bfloat16)
        rt = _to_mesh(route, mesh_device, ttnn.uint32)
        out = ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, rt, res)
        ttnn.synchronize_device(mesh_device)
        if S == 512:
            got = {(i // C, i % C): ttnn.to_torch(s) for i, s in enumerate(ttnn.get_device_tensors(out))}
            inputs.assert_dispatched(got, xin, route, R, C, S)
            logger.info("MAGI DISPATCH S 512: bit-exact")
        us = _traced_us(mesh_device, lambda: ttnn.experimental.moe_block.sparse_dispatch_2d(xbuf, rt, res))
        mb_sent = dests * 2 * W / 1e6  # row copies landed, all chips
        mb_link = hops * 2 * W / 1e6  # link traversals, all chips
        # 8 SP chips x 4 columns, each chip 2 Y directions x 2 links
        logger.info(
            f"MAGI DISPATCH S {S} routed {frac:.3f}: {us:.1f} us | dest/row {dests / max(1, S * N * frac):.2f} "
            f"hops/row {hops / max(1, S * N * frac):.2f} | per chip: landed {mb_sent / N:.2f} MB, "
            f"link {mb_link / N:.2f} MB -> {mb_link / N / max(us, 1e-9) * 1e3 / 4:.2f} GB/s per link direction"
        )
        for t in (xbuf, rt, out):
            ttnn.deallocate(t)
        res.release()

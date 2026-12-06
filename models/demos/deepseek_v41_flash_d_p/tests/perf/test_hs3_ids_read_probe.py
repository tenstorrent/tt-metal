# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.3 op probe (mesh only, no model): the host cost of a chunk's ids readback on an idle device, the old blocking
read (adapter._host_ids: column 0's reads, one wait, to_torch, un-shuffle) vs IDS_READ_ASYNC's non-blocking issue
(tt/ids_read.PendingIds: the reads, a mesh event, the buffers' addresses, the un-shuffle map) and the chain's wait for
it (ids only). Per variant: host ms to return to the caller and to have the ids (median of HS3R_N calls), and the
pieces of the issue (get_device_tensors, the reads, the event, the addresses). The ids of every variant are checked
equal to the engine's. Engine input: uint32 [SP, 1, chunk / SP (+ 4 header words)], server order.

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs3_ids_read_probe.py
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch

import ttnn

BATCH_SHARED = True
CHUNK = 8192


def _med(xs):
    return round(statistics.median(xs), 4)


@pytest.mark.timeout(1800)
def test_hs3_ids_read_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt.ids_read import PendingIds

    n = int(os.environ.get("HS3R_N", "50"))
    sp, tp = (int(x) for x in tuple(mesh_device.shape))
    w = CHUNK // sp
    g = torch.Generator().manual_seed(0)
    nat_want = torch.randint(0, 129_280, (CHUNK,), generator=g)
    perm = torch.randperm(CHUNK, generator=g)  # natural row d at flat index perm[d]
    flat = torch.empty(CHUNK, dtype=torch.int64)
    flat[perm] = nat_want
    rows = torch.cat([flat.view(sp, 1, w), torch.full((sp, 1, 4), 7, dtype=torch.int64)], dim=-1)
    inp = ttnn.from_torch(
        rows.to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh_device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
        ),
    )
    res = {}

    def rec(k, v):
        res.setdefault(k, []).append(v * 1e3)

    def old():
        dev = ttnn.get_device_tensors(inp)
        hs = [ttnn.from_device(dev[r * tp], blocking=r == sp - 1) for r in range(sp)]
        got = torch.cat([ttnn.to_torch(h).reshape(-1)[:w].to(torch.int64) & 0xFFFFFFFF for h in hs])
        nat = torch.empty(CHUNK, dtype=torch.int64)
        nat[:] = got[perm]
        return nat

    for _ in range(3):  # (warm)
        assert torch.equal(old(), nat_want)
        p = PendingIds(mesh_device, inp, perm.clone(), 0xFFFFFFFF, w)
        assert torch.equal(p.get(), nat_want)
    ttnn.synchronize_device(mesh_device)
    for _ in range(n):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        nat = old()
        rec("old: blocking read + to_torch + un-shuffle", time.perf_counter() - t0)
        assert torch.equal(nat, nat_want)
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        p = PendingIds(mesh_device, inp, perm.clone(), 0xFFFFFFFF, w)
        t1 = time.perf_counter()
        nat = p.get()
        t2 = time.perf_counter()
        rec("on: PendingIds issue (returns)", t1 - t0)
        rec("on: issue -> ids (chain, ids only)", t2 - t0)
        assert torch.equal(nat, nat_want)
        # the issue's pieces
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        dev = ttnn.get_device_tensors(inp)
        t1 = time.perf_counter()
        hs = [ttnn.from_device(dev[r * tp], blocking=False) for r in range(sp)]
        t2 = time.perf_counter()
        rng = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(sp - 1, 0))
        ev = ttnn.record_event(mesh_device, 0, device_range=rng)
        t3 = time.perf_counter()
        bufs = [torch.from_dlpack(h.host_buffer().get_shard(ttnn.MeshCoordinate(r, 0))) for r, h in enumerate(hs)]
        _ = [b.data_ptr() for b in bufs]
        t4 = time.perf_counter()
        ttnn.event_synchronize(ev)
        t5 = time.perf_counter()
        rec("piece: get_device_tensors", t1 - t0)
        rec("piece: 8 non-blocking reads", t2 - t1)
        rec("piece: record_event", t3 - t2)
        rec("piece: buffer addresses (dlpack)", t4 - t3)
        rec("piece: event wait after the issue", t5 - t4)
        # the whole mesh tensor in one non-blocking read (every shard), then column 0's buffers
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        hm = ttnn.from_device(inp, blocking=False)
        t1 = time.perf_counter()
        ev = ttnn.record_event(mesh_device, 0, device_range=rng)
        ttnn.event_synchronize(ev)
        t2 = time.perf_counter()
        hb = hm.host_buffer()
        got = torch.cat(
            [
                torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(r, 0)))
                .view(torch.int32)
                .reshape(-1)[:w]
                .to(torch.int64)
                for r in range(sp)
            ]
        )
        rec("mesh read: one from_device (returns)", t1 - t0)
        rec("mesh read: issue -> landed", t2 - t0)
        assert torch.equal(got[perm], nat_want)
    for k, v in res.items():
        print(f"HS3R {k}: median {_med(v)} ms (min {min(v):.4f}, max {max(v):.4f}, n {len(v)})", flush=True)
    ttnn.deallocate(inp)

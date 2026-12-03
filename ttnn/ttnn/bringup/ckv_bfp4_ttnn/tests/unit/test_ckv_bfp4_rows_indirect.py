# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ckv_bfp4_rows_indirect (pone perf-trace Blocker 1): ckv_bfp4_rows with src_row0 / nb / row0 read on the
device from the chunk scalar table (uint32 [1, 64]): the reader and writer resolve theirs at kernel start, the compute
kernel (TRISC) reads nb from the page the reader stages. P's call (tt/history_gather._pack_rows): a served slab
[slots x layers, 1, R, 512] bf16, src_row0 = (slot, layer) b R + a, n = 32 nb rows, row0 = a.
- indirect == direct ckv_bfp4_rows, bit for bit (every record byte), several (a, nb, b), full grid and the 110-core cap;
- the table rewritten without a new prepare;
- THE TRACE PROOF: capture, rewrite (a, nb), replay == eager ckv_bfp4_rows at the new values;
- latency direct vs indirect: one PONE_KERN_CKVROWS {json} line.
KERN_PP_MODE=mock (G0m: build + enqueue only) | device; KERN_PP_MESH (1x1 device default, 4x8 mock)."""

import json
import os
import statistics
import time
from typing import NamedTuple

import pytest
import torch

import ttnn

MODE = os.environ.get("KERN_PP_MODE", "device")
MESH = tuple(int(v) for v in os.environ.get("KERN_PP_MESH", "4x8" if MODE == "mock" else "1x1").split("x"))
REPS = int(os.environ.get("PK_REPS", "30"))
WORDS, R, SLABS, RREC = 64, 512, 4, 1024
W_A, W_NB = 0, 1  # table words of this test: a (first row in the slab), nb (bands)
_PARAMS = {"trace_region_size": 4 << 20}


class Ind(NamedTuple):  # (the indirect-value protocol: deepseek_v41_flash_d_p tt/indirect.Ind has the same fields)
    spec: int
    mul: int = 1
    add: int = 0


def ind(word, shift=0, mul=1, add=0):
    return Ind(word | (shift << 16), mul, add)


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh)


def _u32(mesh, words, device=True):
    kw = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
    return ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=_rep(mesh),
        **kw,
    )


def _write(mesh, table, a, nb):
    w = [0] * WORDS
    w[W_A], w[W_NB] = a, nb
    ttnn.copy_host_to_device_tensor(_u32(mesh, w, device=False), table)


def _records(mesh):
    return ttnn.from_torch(
        torch.zeros(1, 1, RREC, 320, dtype=torch.uint8),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )


def _host(mesh, t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))


@pytest.mark.parametrize("grid", [None, (11, 10)], ids=["full_grid", "cap110"])
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_ckv_bfp4_rows_indirect(mesh_device, grid):
    mesh = mesh_device
    mg = None if grid is None else ttnn.CoreCoord(*grid)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(SLABS, 1, R, 512, generator=g) * torch.pow(
        2.0, torch.randint(-3, 3, (SLABS, 1, R, 1), generator=g).float()
    )
    src = ttnn.from_torch(
        x.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )
    rec_d, rec_i = _records(mesh), _records(mesh)
    table = _u32(mesh, [0] * WORDS)
    calls = [(2, 0, 4), (1, 96, 7), (3, 288, 1), (0, 32, 6)]  # (slab b, first row a, bands nb)
    for b, a, nb in calls:
        _write(mesh, table, a, nb)
        ttnn.bringup.ckv_bfp4_rows(src, rec_d, b * R + a, nb * 32, a, max_grid=mg)
        # src_row0 = a + b R (the slab offset a per-site constant), nb and row0 straight from the table
        ttnn.bringup.ckv_bfp4_rows_indirect(src, rec_i, table, ind(W_A, add=b * R), ind(W_NB), ind(W_A), max_grid=mg)
        if MODE != "mock":
            d, i = _host(mesh, rec_d), _host(mesh, rec_i)
            assert torch.equal(d, i), f"(b {b}, a {a}, nb {nb}): {int((d != i).any(-1).sum())} records differ"
    rec = {"grid": grid, "mode": MODE, "mesh": list(MESH)}
    b = 1
    if MODE != "mock":
        _write(mesh, table, 64, 5)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        ttnn.bringup.ckv_bfp4_rows_indirect(src, rec_i, table, ind(W_A, add=b * R), ind(W_NB), ind(W_A), max_grid=mg)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for a, nb in ((128, 3), (416, 3), (0, 8)):
            _write(mesh, table, a, nb)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ttnn.bringup.ckv_bfp4_rows(src, rec_d, b * R + a, nb * 32, a, max_grid=mg)
            assert torch.equal(_host(mesh, rec_d), _host(mesh, rec_i)), f"replay at (a {a}, nb {nb}) != eager"
        ttnn.release_trace(mesh, tid)
        rec["trace_replays_equal"] = 3

    def timed(fn):
        for _ in range(3):
            fn()
        ttnn.synchronize_device(mesh)
        ts = []
        for _ in range(REPS):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(mesh)
            ts.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        ttnn.synchronize_device(mesh)
        return round(statistics.median(ts), 4), round((time.perf_counter() - t0) * 1e3 / REPS, 4)

    a, nb = 160, 8  # (P's tail at chunk 5120: 2 hs = 256 rows of a ratio-2 source would be 8 bands)
    _write(mesh, table, a, nb)
    rec["direct_sync_ms"], rec["direct_pipe_ms"] = timed(
        lambda: ttnn.bringup.ckv_bfp4_rows(src, rec_d, b * R + a, nb * 32, a, max_grid=mg)
    )
    rec["ind_sync_ms"], rec["ind_pipe_ms"] = timed(
        lambda: ttnn.bringup.ckv_bfp4_rows_indirect(
            src, rec_i, table, ind(W_A, add=b * R), ind(W_NB), ind(W_A), max_grid=mg
        )
    )
    rec["bands"] = nb
    print("PONE_KERN_CKVROWS " + json.dumps(rec), flush=True)

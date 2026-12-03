# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace Blocker 1, op 1: tt/page_copy.PageCopy with indirect values (tt/indirect.py, the fork's
prepare_program indirect option). The RoPE-rows call as P makes it (a TILE table, s0 = (start >> 5) * wt, n pages)
and a ROW_MAJOR one (s0 = start // r): the indirect program reads start from the chunk scalar table.
- indirect == direct, bit for bit, at the same values (TILE and ROW_MAJOR);
- the table rewritten (a new start), no new prepare: the next run copies the new rows;
- THE TRACE PROOF: capture the indirect copy, rewrite the start word, replay: the copy follows (3 starts);
- page_copy() with Ind values picks the indirect program (separate cache key) and never skips on the host;
- latency: direct vs indirect, pipelined (PK_REPS calls, one sync) and synced (median of PK_REPS), one line
  PONE_KERN_PAGECOPY {json}.
KERN_PP_MODE=mock (G0m: build + enqueue only) | device (default); KERN_PP_MESH (1x1 device default, 4x8 mock)."""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND
from models.demos.deepseek_v41_flash_d_p.tt import page_copy as PC

MODE = os.environ.get("KERN_PP_MODE", "device")
MESH = tuple(int(v) for v in os.environ.get("KERN_PP_MESH", "4x8" if MODE == "mock" else "1x1").split("x"))
REPS = int(os.environ.get("PK_REPS", "50"))
WORDS = 64
START = 0  # the start word (chunk_scalars.P_WORDS["start"])
_PARAMS = {"trace_region_size": 4 << 20}


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh)


def _words(start):
    w = [0] * WORDS
    w[START] = start
    w[7] = 0xDEAD  # (other words: never read by these copies)
    return w


def _table(mesh, words):
    return ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )


def _write(mesh, table, words):
    host = ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=_rep(mesh),
    )
    ttnn.copy_host_to_device_tensor(host, table)


def _dev(mesh, t, layout):
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )


def _host(mesh, t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))


def _bits_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


# (layout, table rows, width, rows copied, per-start source page (host), the Ind that reads it from the start word)
CASES = {
    # RoPE rows (tt/rope.RopeTable._rows): TILE, s0 = (start >> 5) * wt, n = rows / 32 * wt
    "rope_tile": (ttnn.TILE_LAYOUT, 4096, 64, 160, lambda s: (s >> 5) * 2, IND.Ind(START, shift=5, mul=2)),
    # CompressRope rows (tt/compressor): ROW_MAJOR, s0 = start // r (r = 4), n = rows / r
    "rows_rm": (ttnn.ROW_MAJOR_LAYOUT, 2048, 64, 40, lambda s: s >> 2, IND.Ind(START, shift=2)),
}


def _pages(layout, rows, width):
    return rows // 32 * (width // 32) if layout == ttnn.TILE_LAYOUT else rows


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_page_copy_indirect(mesh_device, case):
    mesh = mesh_device
    layout, R, W, rows, s0_of, ind = CASES[case]
    n = _pages(layout, rows, W)
    g = torch.Generator().manual_seed(0)
    src_t = torch.randn(1, 1, R, W, generator=g).to(torch.bfloat16)
    src = _dev(mesh, src_t, layout)
    dst_d, dst_i = (_dev(mesh, torch.zeros(1, 1, rows, W, dtype=torch.bfloat16), layout) for _ in range(2))
    table = _table(mesh, _words(0))
    direct = PC.PageCopy(mesh, src, dst_d)
    ind_pc = PC.PageCopy(mesh, src, dst_i, table=table)
    starts = [1000, 37 * 32 + 5, 3 * 128, 0]
    for start in starts:
        _write(mesh, table, _words(start))
        direct(src, dst_d, s0_of(start), 0, n)
        ind_pc(src, dst_i, ind, IND.const(0), IND.const(n))  # (s0 from the table; d0, n constants)
        if MODE == "mock":
            continue
        a, b = _host(mesh, dst_d), _host(mesh, dst_i)
        assert _bits_equal(a, b), f"{case} start {start}: indirect != direct"
        lo = s0_of(start) // (W // 32) * 32 if layout == ttnn.TILE_LAYOUT else s0_of(start)
        want = src_t[0, 0, lo : lo + rows].repeat(a.shape[0], 1, 1, 1).reshape(a.shape)
        assert _bits_equal(a, want), f"{case} start {start}: the copy is not the source rows [{lo}, {lo + rows})"

    # the trace proof: one capture, the start word rewritten between replays
    _write(mesh, table, _words(starts[0]))
    ind_pc(src, dst_i, ind, IND.const(0), IND.const(n))
    ttnn.synchronize_device(mesh)
    rec = {"case": case, "mode": MODE, "mesh": list(MESH)}
    if MODE != "mock":
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        ind_pc(src, dst_i, ind, IND.const(0), IND.const(n))
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for start in (2048 + 64, 96, 5 * 32 + 31):
            _write(mesh, table, _words(start))
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            direct(src, dst_d, s0_of(start), 0, n)
            assert _bits_equal(_host(mesh, dst_d), _host(mesh, dst_i)), f"{case}: replay at start {start} != eager"
        ttnn.release_trace(mesh, tid)
        rec["trace_replays_equal"] = 3

    # latency: direct vs indirect (same values), pipelined and synced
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

    s = starts[0]
    rec["direct_sync_ms"], rec["direct_pipe_ms"] = timed(lambda: direct(src, dst_d, s0_of(s), 0, n))
    rec["ind_sync_ms"], rec["ind_pipe_ms"] = timed(lambda: ind_pc(src, dst_i, ind, IND.const(0), IND.const(n)))
    rec["pages"] = n
    print("PONE_KERN_PAGECOPY " + json.dumps(rec), flush=True)


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_page_copy_function_picks_the_indirect_program(mesh_device):
    """page_copy(): Ind values -> the indirect PageCopy (its own cache entry), ints -> the direct one; an indirect
    n = 0 is dispatched (the device moves nothing) instead of skipped on the host"""
    mesh = mesh_device
    src = _dev(mesh, torch.randn(1, 1, 256, 64).to(torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
    dst = _dev(mesh, torch.zeros(1, 1, 16, 64, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
    table = _table(mesh, _words(40))
    IND.set_table(mesh, table)
    before = len(PC._BY)
    PC.page_copy(src, dst, 40, 0, 16)
    PC.page_copy(src, dst, IND.Ind(START), 0, 16)
    assert len(PC._BY) == before + 2  # (direct and indirect: two entries for one geometry)
    PC.page_copy(src, dst, IND.Ind(START), 0, IND.const(0))  # (n = 0 on the device)
    ttnn.synchronize_device(mesh)
    if MODE != "mock":
        want = _host(mesh, src)[..., 40:56, :]
        assert _bits_equal(_host(mesh, dst), want)

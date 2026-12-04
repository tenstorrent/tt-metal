# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""G1-op / G0m (pone Ph2, track apc): the device pieces of tt/p_apc.py on the 4x8 mesh (FABRIC_1D_RING), standalone (no model): rel7's decode
key slabs in the production layout (column-sharded bfloat8_b ``k_cache`` [U, 1, NL, 128] per chip + replicated head slab ``k_head``) for the four
index-key owners, the APC key store / halo records, P's carry format ([1, 1, 128, 512] bf16 ROW_MAJOR, every chip) and per-user halos.

Every device holds DIFFERENT random content, so a wrong mesh row / column / user / slot / block / layer shows up; comparisons are bit-exact.

  keys   user A (mesh row PAPC_ROW, lane a): publish-like saves of blocks [0, 10) and [10, nb) (two calls, i0 = 0 / 10) into scattered slots; a
         load of the nb blocks into user B (same row, lane b) == A's blocks, bit for bit, on all 8 columns; every other (row, user, block) of
         every slab unchanged; the store slots hold A's tiles.
  head   k_head of B rebuilt from its loaded k_cache (all_gather over the row): entries [0, n) == the natural order of B's k_cache entries,
         other users / rows / entries unchanged.
  halos  a replicated carry per layer -> record slot s on row PAPC_ROW (lanes 1) -> restored into lane b of per-user halos [U, 1, 128, 512];
         == the carry, bit for bit; other lanes / rows unchanged.
  trace  (D8 gate, audit-mem) a small trace captured AFTER every persistent tensor exists and BEFORE the APC calls, replayed after each call
         with TT_METAL_TRACE_ALLOC_TRACKING=1 in the process env: the tracker's execute_trace wrapper raises on any buffer allocated after the
         capture and alive at the replay. Gate: 0 raises.
  timing synced wall ms per call (median of PAPC_REPS, default 5): key save of one 5120 chunk's 10 blocks, key load of nb blocks, head
         rebuild, halo save / restore of part A (PAPC_LAYERS layers). Lines 'PAPC_TIME ...' + PAPC_OUT/papc_<id>.json.

PAPC_MODE=mock: every program built and enqueued on the simulated Galaxy, no checks (G0m). PAPC_CHECK=0: timing only (a 1M slab's host snapshot
would not fit: the checks run at PAPC_CTX=131072 on mesh rows PAPC_ROW and the next one, all columns). Env: PAPC_U (4 = B=16), PAPC_CTX (tokens a
slab holds, default 131072), PAPC_NB (blocks loaded, default all that fit), PAPC_ROW (2), PAPC_LAYERS (20), PAPC_K (key slots, 2048), PAPC_HALO (16).
"""

import json
import os
import random
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

MODE = os.environ.get("PAPC_MODE", "device")
OUT = os.environ.get("PAPC_OUT", "/tmp")
U = int(os.environ.get("PAPC_U", "4"))
CTX = int(os.environ.get("PAPC_CTX", "131072"))
NB = int(os.environ.get("PAPC_NB", "1000000"))
ROW = int(os.environ.get("PAPC_ROW", "2"))
NLAY = int(os.environ.get("PAPC_LAYERS", "20"))
K = int(os.environ.get("PAPC_K", "2048"))
KH = int(os.environ.get("PAPC_HALO", "16"))
REPS = int(os.environ.get("PAPC_REPS", "5"))
HEAD_POS = int(os.environ.get("PAPC_HEAD_POS", "32768"))
TRACE = os.environ.get("TT_METAL_TRACE_ALLOC_TRACKING", "0") == "1"
CHECK = os.environ.get("PAPC_CHECK", "1") == "1" and os.environ.get("PAPC_MODE", "device") != "mock"
SNAP_ROWS = sorted({int(os.environ.get("PAPC_ROW", "2")), (int(os.environ.get("PAPC_ROW", "2")) + 1) % 4})
R_, C_ = 4, 8
ID = f"U{U}-ctx{CTX}-nb{NB}-L{NLAY}-{MODE}{'-trace' if TRACE else ''}"
DP = {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 32 << 20, "l1_small_size": 20480}


class Owner:
    """the decode indexer fields the APC uses (DSV41DecodeIndexer: ratio, cs, k_cache, k_head, n_head, head_pos, mc, ccl)"""

    def __init__(self, md, ratio, g, mc, ccl):
        self.ratio, self.cs, self.head_pos, self.mc, self.ccl = ratio, True, HEAD_POS, mc, ccl
        n_global = -(-(CTX // ratio + 32) // (32 * C_)) * (32 * C_)
        self.nl = n_global // C_
        self.n_head = min(n_global, -(-(HEAD_POS // ratio + 32) // 32) * 32)
        host = (torch.randn(R_ * U, C_, self.nl, 128, generator=g) * 2).to(torch.bfloat16)
        self.k_cache = ttnn.from_torch(
            host,
            device=md,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(R_, C_)),
        )
        hh = (torch.randn(R_ * U, 1, self.n_head, 128, generator=g) * 2).to(torch.bfloat16)
        self.k_head = ttnn.from_torch(
            hh,
            device=md,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(R_, C_)),
        )


def dev(t, r, c):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[r * C_ + c]).float()


def snap(t, rows=range(R_), cols=range(C_)):
    return {(r, c): dev(t, r, c) for r in rows for c in cols}


def ms(fn, md, reps=REPS):
    out = []
    for _ in range(reps):
        ttnn.synchronize_device(md)
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(md)
        out.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(out), out


@pytest.mark.parametrize("mesh_device", [(R_, C_)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DP, id="1d_ring")], indirect=True)
@torch.no_grad()
def test_p_apc_ops(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_full_grid import make_ccl
    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
    from models.demos.gpt_oss.config import mesh_4x8

    md = mesh_device
    mock = MODE == "mock"
    g = torch.Generator().manual_seed(7)
    rng = random.Random(3)
    mc = make_lean(mesh_4x8())
    ccl = make_ccl(md, 2, ttnn.Topology.Ring)
    make_lean_sems(ccl)
    owners = {L: Owner(md, 1 if L == 20 else 2, g, mc, ccl) for L in (2, 8, 14, 20)}
    nb = min(NB, min(PA.KeyBlockGeom.of(ix, C_).max_blocks for ix in owners.values()))
    ks = PA.KStore(md, owners, U, K=K)
    layers = tuple(range(NLAY))
    hs = PA.HaloRecords(md, {"A": layers, "B": ()}, {"A": KH, "B": 0}, lanes=(1, U))
    carry_host = {L: (torch.randn(R_ * C_, 1, 128, 512, generator=g) * 3).to(torch.bfloat16) for L in layers}
    carries = {}
    # (P's carry: [1, 1, 128, 512] on every chip, different per chip here so a wrong chip shows)
    for L in layers:
        carries[L] = ttnn.from_torch(
            carry_host[L].reshape(R_, 1, C_ * 128, 512),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 2), mesh_shape=(R_, C_)),
        )
    halo_dst = {
        L: ttnn.from_torch(
            (torch.randn(R_ * U, 1, 128, 512, generator=g)).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(R_, C_)),
        )
        for L in layers
    }
    head_ids = {}
    # ---- warm (build): every program + the head ids tensor, before the "capture"
    ks.warm()
    hs.warm({1: carries, U: halo_dst})
    for ix in owners.values():
        PA.rebuild_head(ix, {}, 0, head_ids)
    ttnn.synchronize_device(md)
    tid, errs, nrep = None, [], [0]
    if TRACE:
        x_in = ttnn.from_torch(torch.ones(1, 1, 32, 32), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        w_ = ttnn.add(x_in, x_in)  # (the stand-in trace's programs compiled before the capture)
        w2_ = ttnn.multiply(w_, 0.5)
        ttnn.synchronize_device(md)
        ttnn.deallocate(w2_)
        ttnn.deallocate(w_)
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        ttnn.multiply(ttnn.add(x_in, x_in), 0.5)
        ttnn.end_trace_capture(md, tid, cq_id=0)

    def replay(what):
        if tid is None:
            return
        try:
            ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
            nrep[0] += 1
        except RuntimeError as e:
            errs.append(f"{what}: {str(e)[:8000]}")

    a_lane, b_lane = 1 % U, (U - 1)
    A, B = ROW * U + a_lane, ROW * U + b_lane
    assert A != B
    before = {L: snap(ix.k_cache, rows=SNAP_ROWS) for L, ix in owners.items()} if CHECK else None
    head_before = {L: snap(ix.k_head, rows=SNAP_ROWS, cols=[0, 2, 5]) for L, ix in owners.items()} if CHECK else None
    slots = rng.sample(range(K), nb)
    # ---- publish-like saves of A: blocks [0, 10) then [10, nb)
    ks.run("save", {A: (0, slots[:10])})
    replay("key save 0-10")
    for i0 in range(10, nb, 10):  # (as the commits of 5120-token chunks: 10 blocks a call)
        ks.run("save", {A: (i0, slots[i0 : i0 + 10])})
    replay("key saves 10-nb")
    # ---- restore into B
    ks.run("load", {B: (0, slots[:nb])})
    replay("key load")
    n_head_ent = {L: min(ix.n_head, nb * 512 // ix.ratio) for L, ix in owners.items()}
    diag = os.environ.get("PAPC_DIAG", "0") == "1"

    def live_ids():
        try:
            from ttnn._ttnn.operations.trace import get_all_unsafe_tracked_ids

            return sorted(get_all_unsafe_tracked_ids())
        except Exception as e:  # noqa: BLE001
            return f"n/a ({e!r})"

    for L, ix in owners.items():
        PA.rebuild_head(ix, {b_lane: [ROW]}, n_head_ent[L], head_ids)
        if diag:
            logger.info(f"PAPC_DIAG after rebuild_head L{L} (ratio {ix.ratio}): unsafe tracked ids {live_ids()}")
    replay("head rebuild")
    hslot = rng.randrange(KH)
    hs.run("A", "save", 1, {ROW: hslot}, carries)
    replay("halo save")
    hs.run("A", "restore", U, {B: hslot}, halo_dst)
    replay("halo restore")
    ttnn.synchronize_device(md)
    res = {"id": ID, "nb": nb, "U": U, "ctx": CTX, "trace_replays": nrep[0], "trace_errors": errs}
    if CHECK:
        bad = []
        for L, ix in owners.items():
            geo = PA.KeyBlockGeom.of(ix, C_)
            rows_b = nb * geo.nrb * 32  # local rows of the loaded blocks
            for r in SNAP_ROWS:
                for c in range(C_):
                    now = dev(ix.k_cache, r, c)
                    exp = before[L][(r, c)].clone()
                    if r == ROW:
                        exp[b_lane, 0, :rows_b] = exp[a_lane, 0, :rows_b]
                    if not torch.equal(now, exp):
                        bad.append(f"k_cache L{L} ({r},{c})")
                    # the store slot j holds A's block j
                    if r == ROW and c in (0, 7):
                        st = dev(ks.store[L], r, c)
                        for j in (0, 9, 10, nb - 1):
                            blk = before[L][(r, c)][a_lane, 0, j * geo.nrb * 32 : (j + 1) * geo.nrb * 32]
                            if not torch.equal(st[slots[j], 0], blk):
                                bad.append(f"store L{L} ({r},{c}) block {j}")
            # head: B's entries [0, n) in natural order, from B's (= A's) k_cache entries
            n = n_head_ent[L]
            # (entry e = local row e // cols on column e % cols: interleave the columns' rows)
            nat = (
                torch.stack([before[L][(ROW, c)][a_lane, 0] for c in range(C_)], dim=1).reshape(-1, 128)[:n]
                if n
                else None
            )
            for c in (0, 2, 5):
                now = dev(ix.k_head, ROW, c)
                exp = head_before[L][(ROW, c)].clone()
                if n:
                    exp[b_lane, 0, :n] = nat
                if not torch.equal(now, exp):
                    d = (now != exp).nonzero()
                    bad.append(f"k_head L{L} col {c}: {d.shape[0]} values differ, first {d[:3].tolist()}")
            for r in SNAP_ROWS:
                if r != ROW and not torch.equal(dev(ix.k_head, r, 2), head_before[L][(r, 2)]):
                    bad.append(f"k_head L{L} row {r} changed")
        for L in layers:
            for c in range(C_):
                now = dev(halo_dst[L], ROW, c)
                src = carry_host[L].reshape(R_, C_, 128, 512)[ROW, c].float()
                if not torch.equal(now[b_lane, 0], src):
                    bad.append(f"halo L{L} col {c}")
        res["bad"] = bad[:40]
        res["ok"] = not bad and not errs
        logger.info(
            f"PAPC_RESULT ok={res['ok']} bad={len(bad)} trace_replays={nrep[0]} trace_errors={len(errs)} {bad[:6]}"
        )
        before = head_before = None
    if not mock:
        # ---- latency (synced, median of REPS)
        t = {}
        t["key_save_10blk"] = ms(lambda: ks.run("save", {A: (0, slots[:10])}), md)
        t[f"key_load_{nb}blk"] = ms(lambda: ks.run("load", {B: (0, slots[:nb])}), md)
        t["key_load_128blk"] = ms(lambda: ks.run("load", {B: (0, slots[:128])}), md)
        t["head_rebuild_4owners"] = ms(
            lambda: [PA.rebuild_head(ix, {b_lane: [ROW]}, n_head_ent[L], head_ids) for L, ix in owners.items()], md
        )
        t[f"halo_save_{NLAY}L"] = ms(lambda: hs.run("A", "save", 1, {ROW: hslot}, carries), md)
        t[f"halo_restore_{NLAY}L"] = ms(lambda: hs.run("A", "restore", U, {B: hslot}, halo_dst), md)
        res["ms"] = {k: {"median": round(v[0], 3), "reps": [round(x, 3) for x in v[1]]} for k, v in t.items()}
        for k, v in t.items():
            logger.info(
                f"PAPC_TIME {ID} {k} median {v[0]:.3f} ms (synced, {len(v[1])} reps: {[round(x, 2) for x in v[1]]})"
            )
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"papc_{ID}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if tid is not None:
        ttnn.release_trace(md, tid)
    assert not errs, errs[:3]
    if CHECK:
        assert res["ok"], res["bad"][:10]


XHIT = int(os.environ.get("PAPC_XHIT", "65536"))  # tokens of the cross-row hit (rel7's measured size: 64.5k)
XSRC, XDST = int(os.environ.get("PAPC_XSRC", "1")), int(os.environ.get("PAPC_XDST", "3"))


def _row_ids(md, row, vals, n):
    """uint32 RM [1, n] per chip: ``vals`` on mesh row ``row``, SKIP elsewhere (and past len(vals))"""
    t = torch.full((R_, n), 0xFFFFFFFF, dtype=torch.int64)
    t[row, : vals.numel()] = vals
    return ttnn.from_torch(
        t.to(torch.int32),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(R_, C_)),
    )


@pytest.mark.parametrize("mesh_device", [(R_, C_)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DP, id="1d_ring")], indirect=True)
@torch.no_grad()
def test_p_apc_xrow_ops(mesh_device):
    """A-11 cross-row copy (PoneXrow, d2d rows mode) of an XHIT-token hit from mesh row XSRC to XDST: pool rows (fp8, rel7's XrowD2D), bfp8 key-store slots
    of the 4 owners, a halo A record; bit-exact (donor == receiver, other rows untouched), latency (synced, median of PAPC_REPS), trace tracker.
    """
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_full_grid import make_ccl
    from models.demos.blackhole.deepseek_v41_flash.tt.ccl_lean import make_lean, make_lean_sems
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import (
        PagedKVPool,
        paged_gather_rows,
        paged_scatter_rows,
    )
    from models.demos.gpt_oss.config import mesh_4x8

    md = mesh_device
    mock = MODE == "mock"
    g = torch.Generator().manual_seed(17)
    rng = random.Random(9)
    mc = make_lean(mesh_4x8())
    ccl = make_ccl(md, 2, ttnn.Topology.Ring)
    make_lean_sems(ccl)
    npages = XHIT // 128 * 2 + 64
    pool = PagedKVPool(md, U, npages, 40, XHIT + 1024, ring_rows=288, dtype=ttnn.fp8_e4m3)
    model = SimpleNamespace(md=md, rows=R_, cols=C_, pool=pool, U=U)
    owners = {L: Owner(md, 1 if L == 20 else 2, g, mc, ccl) for L in (2, 8, 14, 20)}
    ks = PA.KStore(md, owners, U, K=K)
    layers = tuple(range(NLAY))
    hs = PA.HaloRecords(md, {"A": layers, "B": ()}, {"A": KH, "B": 0}, lanes=(1, U))
    carries = {
        L: ttnn.from_torch(
            (torch.randn(R_, 1, C_ * 128, 512, generator=g) * 3).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 2), mesh_shape=(R_, C_)),
        )
        for L in layers
    }
    ks.warm()
    hs.warm({1: carries})
    xr = PA.PoneXrow(model, ks, hs)
    xr.warm()
    nb = XHIT // 512
    # donor content: pool rows of scattered donor pages, key slots saved from user A's k_cache, one halo record
    src_pages = torch.tensor(rng.sample(range(npages), XHIT // 128), dtype=torch.long)
    dst_pages = torch.tensor(rng.sample(range(npages), XHIT // 128), dtype=torch.long)
    ps, pd = PA.latent_row_pairs(src_pages, dst_pages, XHIT)
    N = int(ps.numel())
    CH = 8192
    for a in range(0, N, CH):
        n = min(CH, N - a)
        rows = ttnn.from_torch(
            (torch.randn(n, 512, generator=g) * 2).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ids = _row_ids(md, XSRC, ps[a : a + n], n)
        paged_scatter_rows(pool.pool, rows, ids)
        ttnn.deallocate(rows)
        ttnn.deallocate(ids)
    A = XSRC * U
    src_slots = rng.sample(range(K), nb)
    dst_slots = rng.sample(range(K), nb)
    for i0 in range(0, nb, 10):
        ks.run("save", {A: (i0, src_slots[i0 : i0 + 10])})
    hsrc, hdst = rng.randrange(KH), rng.randrange(KH)
    hs.run("A", "save", 1, {XSRC: hsrc}, carries)
    ttnn.synchronize_device(md)
    tid, errs, nrep = None, [], [0]
    if TRACE:
        x_in = ttnn.from_torch(torch.ones(1, 1, 32, 32), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        w_ = ttnn.add(x_in, x_in)
        w2_ = ttnn.multiply(w_, 0.5)
        ttnn.synchronize_device(md)
        ttnn.deallocate(w2_)
        ttnn.deallocate(w_)
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        ttnn.multiply(ttnn.add(x_in, x_in), 0.5)
        ttnn.end_trace_capture(md, tid, cq_id=0)

    def replay(what):
        if tid is None:
            return
        try:
            ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
            nrep[0] += 1
        except RuntimeError as e:
            errs.append(f"{what}: {str(e)[:8000]}")

    pairs = list(zip(src_slots, dst_slots))
    xr.move_latents(XSRC, XDST, ps, pd)
    replay("latents")
    xr.move_keys(XSRC, XDST, pairs)
    replay("keys")
    xr.move_halos(XSRC, XDST, [("A", hsrc, hdst)])
    replay("halos")
    ttnn.synchronize_device(md)
    res = {
        "id": f"xrow-{ID}-hit{XHIT}-{XSRC}to{XDST}",
        "rows": N,
        "blocks": nb,
        "trace_replays": nrep[0],
        "trace_errors": errs,
    }
    if CHECK:
        bad = []
        for a in range(
            0, N, CH
        ):  # pool rows: donor row's rows == receiving row's rows (bf16 of the fp8, exact), all columns
            n = min(CH, N - a)
            gs = paged_gather_rows(pool.pool, _row_ids(md, XSRC, ps[a : a + n], n))
            gd = paged_gather_rows(pool.pool, _row_ids(md, XDST, pd[a : a + n], n))
            for c in (0, 3, 7):
                if not torch.equal(dev(gs, XSRC, c), dev(gd, XDST, c)):
                    bad.append(f"latents rows {a}+ col {c}")
            ttnn.deallocate(gs)
            ttnn.deallocate(gd)
        for L, st in ks.store.items():
            for c in (0, 5):
                s_, d_ = dev(st, XSRC, c), dev(st, XDST, c)
                if not torch.equal(d_[torch.tensor(dst_slots)], s_[torch.tensor(src_slots)]):
                    bad.append(f"key slots L{L} col {c}")
        NL = len(layers)
        for c in (0, 6):
            s_, d_ = dev(hs.store["A"], XSRC, c), dev(hs.store["A"], XDST, c)
            if not torch.equal(d_[hdst * NL : (hdst + 1) * NL], s_[hsrc * NL : (hsrc + 1) * NL]):
                bad.append(f"halo record col {c}")
        res["bad"], res["ok"] = bad[:40], (not bad and not errs)
        logger.info(
            f"PAPC_XROW_RESULT ok={res['ok']} bad={len(bad)} trace_replays={nrep[0]} trace_errors={len(errs)} {bad[:6]}"
        )
    if not mock:
        t = {
            f"xrow_latents_{XHIT // 1024}k": ms(lambda: xr.move_latents(XSRC, XDST, ps, pd), md),
            f"xrow_keys_{nb}blk": ms(lambda: xr.move_keys(XSRC, XDST, pairs), md),
            f"xrow_halo_{NLAY}L": ms(lambda: xr.move_halos(XSRC, XDST, [("A", hsrc, hdst)]), md),
            f"xrow_total_{XHIT // 1024}k": ms(
                lambda: (
                    xr.move_latents(XSRC, XDST, ps, pd),
                    xr.move_keys(XSRC, XDST, pairs),
                    xr.move_halos(XSRC, XDST, [("A", hsrc, hdst)]),
                ),
                md,
            ),
        }
        res["ms"] = {k: {"median": round(v[0], 3), "reps": [round(x, 3) for x in v[1]]} for k, v in t.items()}
        for k, v in t.items():
            logger.info(
                f"PAPC_TIME {res['id']} {k} median {v[0]:.3f} ms (synced, {len(v[1])} reps: {[round(x, 2) for x in v[1]]})"
            )
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"papc_{res['id']}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if tid is not None:
        ttnn.release_trace(md, tid)
    assert not errs, errs[:3]
    if CHECK:
        assert res["ok"], res["bad"][:10]


@pytest.mark.parametrize("mesh_device", [(R_, C_)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DP, id="1d_ring")], indirect=True)
@torch.no_grad()
def test_p_apc_contig_rows(mesh_device):
    """PONE_APC_CONTIG_ROWS (apc e7ee25608df): part A records (different per chip) saved into slot s on mesh row ROW, then restored (lanes 1)
    (a) into the per-layer stage [1, 1, 128, 512] (today's path) and (b) into ONE [1, 1, nl x 128, 512] staging through run_contig (layer j's
    base = staging + contig_offsets(nl, DRAM banks)[j]). Gate: on every chip of row ROW, staging rows [j x 128, (j + 1) x 128) == stage[layer j]
    == the saved carry, bit for bit; rows past the part's layers and every other mesh row's staging unchanged (lanes-1 table: SKIP there).
    Timing: synced ms of both restores (PAPC_REPS). Env: PAPC_LAYERS (part A layers, 20), PAPC_NL (staging layers, 40).
    """
    md = mesh_device
    mock = MODE == "mock"
    g = torch.Generator().manual_seed(11)
    rng = random.Random(5)
    nl = int(os.environ.get("PAPC_NL", "40"))
    layers = tuple(range(NLAY))
    hs = PA.HaloRecords(md, {"A": layers, "B": ()}, {"A": KH, "B": 0}, lanes=(1, U))
    banks = ttnn.get_memory_view(md, ttnn.BufferType.DRAM).num_banks
    offs = PA.contig_offsets(nl, banks)

    def rm(x):
        return ttnn.from_torch(
            x,
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 2), mesh_shape=(R_, C_)),
        )

    carry_host = {L: (torch.randn(R_ * C_, 1, 128, 512, generator=g) * 3).to(torch.bfloat16) for L in layers}
    carries = {L: rm(carry_host[L].reshape(R_, 1, C_ * 128, 512)) for L in layers}
    stage = {L: rm(torch.zeros(R_, 1, C_ * 128, 512, dtype=torch.bfloat16)) for L in layers}
    fill = (torch.randn(R_ * C_, 1, nl * 128, 512, generator=g)).to(torch.bfloat16)
    big = rm(fill.reshape(R_, 1, C_ * nl * 128, 512))  # (chip (r, c) gets fill[r x C + c])
    # (warm: the same compile-time args as the per-layer restore -> the same program)
    hs.run("A", "restore", 1, {}, stage)
    hs.run_contig("A", {}, big, offs)
    slot = rng.randrange(KH)
    hs.run("A", "save", 1, {ROW: slot}, carries)
    hs.run("A", "restore", 1, {ROW: slot}, stage)
    hs.run_contig("A", {ROW: slot}, big, offs)
    ttnn.synchronize_device(md)
    res = {"id": f"contig-L{NLAY}-nl{nl}-{MODE}", "banks": int(banks), "offs": offs[:4]}
    if not mock:
        bad = []
        for r in range(R_):
            for c in range(C_):
                now = dev(big, r, c).reshape(nl * 128, 512)
                exp = fill[r * C_ + c, 0].float().clone()
                if r == ROW:
                    for j, L in enumerate(layers):
                        st = dev(stage[L], r, c).reshape(128, 512)
                        want = carry_host[L][r * C_ + c, 0].float()
                        if not torch.equal(st, want):
                            bad.append(f"stage L{L} ({r},{c})")
                        exp[j * 128 : (j + 1) * 128] = want
                if not torch.equal(now, exp):
                    d = (now != exp).any(dim=1).nonzero().flatten()
                    bad.append(f"staging ({r},{c}) rows {d[:4].tolist()}..{d[-1:].tolist()} ({d.numel()} rows differ)")
        res["ok"], res["bad"] = not bad, bad
        t = {
            f"restore_per_layer_{NLAY}L": ms(lambda: hs.run("A", "restore", 1, {ROW: slot}, stage), md),
            f"restore_contig_{NLAY}L": ms(lambda: hs.run_contig("A", {ROW: slot}, big, offs), md),
        }
        res["ms"] = {k: {"median": round(v[0], 3), "reps": [round(x, 3) for x in v[1]]} for k, v in t.items()}
        logger.info(
            f"PAPC_CONTIG_RESULT ok={res['ok']} banks={banks} offs={offs[:4]} bad={len(bad)} {bad[:6]} "
            + " ".join(f"{k}={v[0]:.3f}ms" for k, v in t.items())
        )
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"papc_{res['id']}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if not mock:
        assert res["ok"], res["bad"][:10]

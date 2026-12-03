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
            errs.append(f"{what}: {str(e)[:1500]}")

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
    for L, ix in owners.items():
        PA.rebuild_head(ix, {b_lane: [ROW]}, n_head_ent[L], head_ids)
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

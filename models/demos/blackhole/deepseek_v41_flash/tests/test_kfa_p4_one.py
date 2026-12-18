# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_ATTN_P4 one-chip check (1x1 mesh): stock vs fused programs of tt/kf_attn_p4.py, bit for bit and traced us per call.

  q part   ol_idx.idx_qpost + pf_fp4.fp4_fused (2 programs)  vs  kf_attn_p4.qpost_fp4 (1 program), R = U * n query rows
  k part   ol_idx.key_rows + ol_kappend.key_append (2 programs)  vs  kf_attn_p4.keyrows_append (1 program), on two copies of the
           same k_cache / k_head slabs (updated in place)

Env: KFA_OUT (json dir), KFA_P4_R (q part rows, default 4,6,8,12,16), KFA_P4_UN (k part U x n, default 1x4,2x4,4x4,1x6,2x6),
KFA_P4_PARTS (default q,k), KFA_N (calls per trace, 20), KFA_REPS (timed replays, 7). The catalog env of the served B is expected in
the process env; the flags the two chains need are defaulted below. Prints KFA_P4 lines, writes KFA_OUT/kfa_p4.json.
"""
import json
import os
import time

import torch

import ttnn

for _k, _v in (
    ("DSV41_OL_QPOST", "1"),
    ("DSV41_OL_QPOST2", "1"),
    ("DSV41_OL_QL1", "1"),
    ("DSV41_FP4_NB1", "1"),
    ("DSV41_OL_KEYROWS", "1"),
    ("DSV41_KAPPEND", "1"),
):
    os.environ.setdefault(_k, _v)

OUT = os.environ.get("KFA_OUT", "/tmp")
Rs = [int(v) for v in os.environ.get("KFA_P4_R", "4,6,8,12,16").split(",") if v]
UNs = [tuple(int(a) for a in v.split("x")) for v in os.environ.get("KFA_P4_UN", "1x4,2x4,4x4,1x6,2x6").split(",") if v]
PARTS = os.environ.get("KFA_P4_PARTS", "q,k").split(",")
N = int(os.environ.get("KFA_N", "20"))
REPS = int(os.environ.get("KFA_REPS", "7"))
N_LOCAL, N_HEAD = 256, 128  # slab rows per user (column-sharded local slots / head entries)


def _log(m):
    print(m, flush=True)


def traced_us(md, fn, n=N, reps=REPS):
    """median and min us per call of fn over `reps` replays of a trace of n calls (host wall / n, blocking replays)"""
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    for _ in range(2):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) / n * 1e6)
    ttnn.release_trace(md, tid)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def bits(md, t):
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).contiguous()
    return x.view(torch.uint8).clone()


def part_q(md, res, P4):
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx, pf_fp4

    ql1 = os.environ.get("DSV41_OL_QL1", "0") == "1"
    g = torch.Generator().manual_seed(4)
    for R in Rs:
        qlin = ttnn.from_torch(
            (torch.randn(1, 1, R, 4096, generator=g) * 3).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.L1_MEMORY_CONFIG,  # the served wq_b output (DSV41_OL_QPOST: L1 interleaved)
        )
        ang = torch.rand(R, 1, 1, 128, generator=g) * 6.3
        C = ttnn.from_torch(ang.cos().to(torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        S = ttnn.from_torch(ang.sin().to(torch.bfloat16), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        r = {"R": R, "reason": P4.qpost_fp4_reason(qlin, C, S, R)}
        if r["reason"] is None:
            r["nblk"] = P4.qpost_fp4_layout(R * 4, *res["grid"])[0]

            def stock():
                q = ol_idx.idx_qpost(qlin, C, S, R, out_l1=True)
                o = pf_fp4.fp4_fused(q, out_l1=ql1)
                ttnn.deallocate(q)
                return o

            def fused():
                return P4.qpost_fp4(qlin, C, S, R, out_l1=ql1)

            a, b = stock(), fused()
            ba, bb = bits(md, a), bits(md, b)
            r["bits"] = "BITEXACT" if torch.equal(ba, bb) else f"DIFF {int((ba != bb).sum())} bytes of {ba.numel()}"
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            r["stock_us"] = traced_us(md, lambda: ttnn.deallocate(stock()))
            r["fused_us"] = traced_us(md, lambda: ttnn.deallocate(fused()))
        res.setdefault("q", []).append(r)
        _log(f"KFA_P4 part=q {json.dumps(r)}")
        for t in (qlin, C, S):
            ttnn.deallocate(t)


def part_k(md, res, P4):
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx, ol_kappend

    g = torch.Generator().manual_seed(5)
    for U, n in UNs:
        R = U * n
        k = ttnn.from_torch(
            torch.randn(1, 1, R, 128, generator=g).to(torch.bfloat16),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kcfg = ttnn.create_sharded_memory_config(
            shape=(32, 128),
            core_grid=ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        hc = torch.randn(U, 1, N_LOCAL, 128, generator=g)
        hh = torch.randn(U, 1, N_HEAD, 128, generator=g)

        def slabs():
            up = lambda t: ttnn.from_torch(
                t, device=md, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            return up(hc), up(hh)

        # block index j of user u: local slot 40 + 7 u + j (every other one skipped, as a ratio-2 owner column), head entry
        # 90 + j (-1 from j = 3: past n_head in a real step)
        ent = [[(40 + 7 * u + j) if (j + u) % 2 == 0 else -1 for u in range(U)] for j in range(n)]
        enh = [[(90 + j) if j < 3 else -1 for u in range(U)] for j in range(n)]
        up_i = lambda v: ttnn.from_torch(
            torch.tensor(v, dtype=torch.int32), device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ents, ents_head = [up_i(v) for v in ent], [up_i(v) for v in enh]
        kc_s, kh_s = slabs()
        kc_f, kh_f = slabs()
        r = {"U": U, "n": n, "reason": P4.keyrows_append_reason(k, U, n, kcfg, kc_f, kh_f, ents, ents_head)}
        if r["reason"] is None:

            def stock():
                kjs = ol_idx.key_rows(k, U, n, kcfg)
                ol_kappend.key_append(kjs, kc_s, kh_s, ents, ents_head, U, n)
                for kj in kjs:
                    ttnn.deallocate(kj)

            def fused():
                assert P4.keyrows_append(k, U, n, kcfg, kc_f, kh_f, ents, ents_head)

            stock()
            fused()
            ok = [torch.equal(bits(md, a), bits(md, b)) for a, b in ((kc_s, kc_f), (kh_s, kh_f))]
            r["bits"] = "BITEXACT" if all(ok) else f"DIFF k_cache={not ok[0]} k_head={not ok[1]}"
            # sanity: the stock path wrote something (the slab differs from a fresh copy)
            kc0, _ = slabs()
            r["stock_wrote"] = not torch.equal(bits(md, kc0), bits(md, kc_s))
            ttnn.deallocate(kc0)
            r["stock_us"] = traced_us(md, stock)
            r["fused_us"] = traced_us(md, fused)
        res.setdefault("k", []).append(r)
        _log(f"KFA_P4 part=k {json.dumps(r)}")
        for t in [k, kc_s, kh_s, kc_f, kh_f] + ents + ents_head:
            ttnn.deallocate(t)


@torch.no_grad()
def test_kfa_p4_one():
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_p4 as P4

    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=200_000_000)
    res = {"N": N, "REPS": REPS, "env": {k: v for k, v in os.environ.items() if k.startswith("DSV41_")}}
    try:
        grid = md.compute_with_storage_grid_size()
        res["grid"] = [int(grid.x), int(grid.y)]
        for p in PARTS:
            globals()[f"part_{p}"](md, res, P4)
    finally:
        json.dump(res, open(os.path.join(OUT, "kfa_p4.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)
    bad = [r for p in ("q", "k") for r in res.get(p, []) if r.get("bits", "BITEXACT") != "BITEXACT"]
    assert not bad, bad

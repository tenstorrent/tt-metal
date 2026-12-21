# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_attn P3 one-chip test (1x1 mesh): DSV41_KF_ATTN_QKS (tt/kf_attn_qks.attend: qk_heads + paged KV step + sparse SDPA (+ post) as
one program) against the stock pair of programs of _paged_attend (qkh_kvstep.qkh_kv_step, or qk_heads + paged_kv_step when that is not
covered, then sdpa2.sparse_sdpa_v2), for the layer kinds of the paged decode at every T:
  w  window layer (ratio 0, 128 keys)       c2 / c1  compressed reader, ratio 2 / 1 (indexer selection, no latent write)
  o2 / o1  owner, ratio 2 / 1 (latent write: every page entry waits for the pool writes)
Bits: q_rot, the index rows, the whole pool after the step and the SDPA output (its written part: every output buffer of both arms is
pre-filled with the same pattern, so rows the kernels do not write compare equal) with torch.equal on integer views.
Time: median us per call of a trace of KFA_N calls (KFA_REPS replays), stock vs fused, position set 'mid' only.

Env: KFA_OUT (json dir, kfa_qks.json), KFA_T (4,6,8,12,16,24), KFA_QKS_KINDS (w,c2,c1,o2,o1), KFA_QKS_POS (mid,short,inact),
KFA_QKS_POST (served = what _paged_attend picks at that T with the catalog env; or none / tile / compact), KFA_N (20), KFA_REPS (7),
KFA_QKS_TIME (1). The catalog env of the served B (decode_opt/rel10/kf_attn/inputs/cat_b*.list) is expected in the process env.
Prints KFA_QKS lines (one per case) and KFA_QKS_DONE.
"""

import json
import os
import time

import torch

import ttnn

OUT = os.environ.get("KFA_OUT", "/tmp")
Ts = [int(v) for v in os.environ.get("KFA_T", "4,6,8,12,16,24").split(",") if v]
KINDS = os.environ.get("KFA_QKS_KINDS", "w,c2,c1,o2,o1").split(",")
POSS = os.environ.get("KFA_QKS_POS", "mid,short,inact").split(",")
POST = os.environ.get("KFA_QKS_POST", "served")
N = int(os.environ.get("KFA_N", "20"))
REPS = int(os.environ.get("KFA_REPS", "7"))
TIME = os.environ.get("KFA_QKS_TIME", "1") == "1"
SIDX = (
    os.environ.get("KFA_QKS_SIDX", "0") == "1"
)  # rf-lat: a third arm 'sidx' = fused with DSV41_RFL_S2IDX=1 (bits vs stock, time)
NQ = {4: 4, 6: 6, 8: 4, 12: 6, 16: 4, 24: 6}  # rows per user = k + 1 (B = 4 / 8 / 16, k = 3 / 5)
KIND = {"w": (0, False), "c2": (2, False), "c1": (1, False), "o2": (2, True), "o1": (1, True)}
SRC = {0: 0, 2: 128, 1: 192}  # paged_ops.SRC_OFF of the layer 14 (ratio 2) / 20 (ratio 1) sources
NPAGES, RING, MAXP = 8, 160, -(-1048832 // 128)


def _log(m):
    print(m, flush=True)


def traced_us(md, fn, n=N, reps=REPS):
    """median us per call of fn over `reps` replays of a trace of n calls (host wall / n, blocking replays), and the best"""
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
    """the tensor's bytes as an integer view (fp8 has no single-device to_torch: mesh composer, as tests/test_lat2_micro._qk_job)"""
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).contiguous()
    return x.view(torch.uint8).clone()


class _Prefill:
    """ttnn.allocate_tensor_on_device -> a tensor holding a fixed pattern (outputs of both arms start equal, so bytes the kernels do
    not write compare equal; exactness runs only: from_torch cannot run inside a trace)"""

    def __enter__(self):
        self.orig = ttnn.allocate_tensor_on_device

        def alloc(shape, dtype, layout, device, mem_config=None):
            shp = [int(v) for v in shape]
            if dtype == ttnn.uint32:
                t = torch.full(shp, 0x3A5A5A5A, dtype=torch.int32)
            else:
                t = torch.full(shp, -1234.0, dtype=torch.bfloat16)
            return ttnn.from_torch(
                t, device=device, dtype=dtype, layout=layout, memory_config=mem_config or ttnn.DRAM_MEMORY_CONFIG
            )

        ttnn.allocate_tensor_on_device = alloc
        return self

    def __exit__(self, *a):
        ttnn.allocate_tensor_on_device = self.orig


def positions(T, nq, which):
    U = T // nq
    if which == "short":  # windows shorter than 128, few compressed entries (no indexer selection)
        return [3 + 5 * u + j for u in range(U) for j in range(nq)]
    p = [8000 + 37 * u + j for u in range(U) for j in range(nq)]
    if which == "inact":  # the last row of every user inactive (pos -1)
        p = [-1 if (i % nq) == nq - 1 else v for i, v in enumerate(p)]
    return p


@torch.no_grad()
def test_kfa_qks_one():
    from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as KQS
    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=200_000_000)
    res = {
        "Ts": Ts,
        "N": N,
        "REPS": REPS,
        "env": {k: v for k, v in os.environ.items() if k.startswith("DSV41_")},
        "cases": [],
    }
    try:
        grid = md.compute_with_storage_grid_size()
        res["grid"] = [int(grid.x), int(grid.y)]
        up = lambda t, dt, lay: ttnn.from_torch(
            t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        split = int(os.environ.get("DSV41_SPARSE_SPLIT", "5"))
        g = torch.Generator().manual_seed(17)
        sink = up(torch.randn(1, 1, 1, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        scale = 512**-0.5
        for T in Ts:
            nq = NQ[T]
            U = T // nq
            base_pool = (torch.randn(1, 1, NPAGES * P.PAGE_ROWS + U * RING, 512, generator=g) * 0.5).to(
                torch.float8_e4m3fn
            )
            pt = up(
                torch.randint(0, NPAGES, (U, MAXP), generator=g, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
            )
            kvn = up(torch.randn(1, 1, T, 512, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            q = up(torch.randn(1, 1, T, 4096, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            lat = up(torch.randn(1, 1, T, 512, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            chh, shh = torch.ones(1, T, 1, 512), torch.zeros(1, T, 1, 512)
            ang = torch.rand(T, 64, generator=g) * 6.28
            chh[0, :, 0, 448:], shh[0, :, 0, 448:] = torch.cos(ang), torch.sin(ang)
            ch = up(chh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            sh = up(shh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            nsh = up((-shh).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            fits = S2.post_fits(T, ckc)
            posts = {"served": ["served"], "none": [None], "tile": [False], "compact": [True]}.get(POST, [None])
            for kind in KINDS:
                ratio, has_lat = KIND[kind]
                topk = P.WINDOW + (512 if ratio else 0)
                for which in POSS:
                    pos_h = positions(T, nq, which)
                    pos = up(torch.tensor(pos_h, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                    ids = None
                    if ratio:
                        rows = []
                        rnd = torch.Generator().manual_seed(T * 100 + ratio)
                        for p in pos_h:
                            n_e = (max(p, 0) + 1) // ratio
                            pick = (
                                torch.randperm(max(n_e, 1), generator=rnd)[:512].sort().values.tolist()
                                if n_e > 512
                                else []
                            )
                            rows.append(pick + [0] * (512 - len(pick)))
                        ids = up(
                            torch.tensor(rows, dtype=torch.int32).reshape(T, 1, 1, 512),
                            ttnn.uint32,
                            ttnn.ROW_MAJOR_LAYOUT,
                        )
                    kvs = dict(
                        ring_base=NPAGES * P.PAGE_ROWS,
                        layer_key=5,
                        ratio=ratio,
                        src_off=SRC[ratio],
                        topk_out=topk,
                        ring_rows=RING,
                        nq=nq,
                    )
                    latt = lat if has_lat else None
                    for pc in posts:
                        if (
                            pc == "served"
                        ):  # as _paged_attend: post when ATTN_POSTFUSE + S2_POST fit, compact with the skinny chain (T <= 16)
                            served = AF.flag("DSV41_ATTN_POSTFUSE") and S2.post_ok(T, ckc)
                            skin = T <= 16 and os.environ.get("DSV41_SKINNY_WOAB") == "1"
                            pc = (skin and os.environ.get("DSV41_SKINNY_COMPACT", "1") == "1") if served else None
                        if pc is not None and (not fits or (pc and T > 16)):
                            continue
                        post = None if pc is None else dict(c=ch, s=nsh, nh=9, compact=bool(pc))
                        tag = f"T={T} kind={kind} pos={which} post={'none' if pc is None else ('compact' if pc else 'tile')}"

                        def stock(pool):
                            d = QKF.Deferred(kvn, q, ch, sh, T)
                            f = QKF.qkh_kv_step(d, pool, latt, pos, pt, ids, **kvs) if QKF.enabled() else None
                            if f is None:
                                qr = qk_heads(kvn, q, ch, sh, T)
                                idx = P.paged_kv_step(pool, qr, latt, pos, pt, ids, **kvs)
                            else:
                                qr, idx = f
                            q32 = ttnn.reshape(qr, (1, T, 32, 512), (1, T, 32, 512))
                            o = S2.sparse_sdpa_v2(q32, pool, idx, 512, scale, 128, split, ckc, sink, W=4, post=post)
                            return qr, idx, o

                        def fused(pool):
                            d = QKF.Deferred(kvn, q, ch, sh, T)
                            return KQS.attend(
                                d,
                                pool,
                                latt,
                                pos,
                                pt,
                                ids,
                                kvs,
                                scale=scale,
                                split=split,
                                ckc=ckc,
                                sink=sink,
                                post=post,
                            )

                        lay, why = KQS.choose_layout(int(grid.x), int(grid.y), T, T, split, topk)
                        case = {"T": T, "kind": kind, "pos": which, "post": tag.split("post=")[1]}
                        if lay is not None:
                            case["layout"] = {k: lay[k] for k in ("G", "w", "upc", "upr", "nsplit")} | {
                                "n_s2": len(lay["s2"]),
                                "n_copy": len(lay["ca"]),
                                "n_rope": len(lay["cb"]),
                                "n_kv": len(lay["kv"]),
                            }
                            case["cb_bytes"] = KQS.cb_bytes(lay, T, topk, MAXP, post)
                        else:
                            case["layout"] = f"stock ({why})"

                        def sidx(pool):
                            os.environ["DSV41_RFL_S2IDX"] = "1"
                            try:
                                return fused(pool)
                            finally:
                                os.environ["DSV41_RFL_S2IDX"] = "0"

                        outs = {}
                        arms = (("stock", stock), ("fused", fused)) + ((("sidx", sidx),) if SIDX else ())
                        for arm, fn in arms:
                            pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                            with _Prefill():
                                r = fn(pool)
                            ttnn.synchronize_device(md)
                            if r is None:
                                break
                            qr, idx, o = r
                            outs[arm] = [bits(md, qr), bits(md, idx), bits(md, pool), bits(md, o)]
                        if len(outs) < 2:
                            case["bits"] = "NOT COVERED"
                        else:
                            bad = [
                                n
                                for n, a, b in zip(("q_rot", "idx", "pool", "out"), outs["stock"], outs["fused"])
                                if not torch.equal(a, b)
                            ]
                            moved = not torch.equal(
                                outs["stock"][2], bits(md, up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT))
                            )
                            case["bits"] = ("IDENTICAL" if not bad else f"DIFF {bad}") + (
                                "" if moved else " (pool unchanged?)"
                            )
                            if "sidx" in outs:
                                bad = [
                                    n
                                    for n, a, b in zip(("q_rot", "idx", "pool", "out"), outs["stock"], outs["sidx"])
                                    if not torch.equal(a, b)
                                ]
                                case["sidx_bits"] = "IDENTICAL" if not bad else f"DIFF {bad}"
                        if TIME and which == POSS[0] and case["bits"] != "NOT COVERED":
                            pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                            case["stock_us"] = traced_us(md, lambda: stock(pool))
                            case["fused_us"] = traced_us(md, lambda: fused(pool))
                            if SIDX:
                                case["sidx_us"] = traced_us(md, lambda: sidx(pool))
                        res["cases"].append(case)
                        _log(
                            f"KFA_QKS {tag} bits={case['bits']} sidx_bits={case.get('sidx_bits')} stock_us={case.get('stock_us')} fused_us={case.get('fused_us')} sidx_us={case.get('sidx_us')} layout={json.dumps(case['layout'])}"
                        )
        _log("KFA_QKS_DONE")
    finally:
        json.dump(res, open(os.path.join(OUT, "kfa_qks.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)

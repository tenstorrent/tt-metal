# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip (G1) for the L4 layer tiny-op levers: flag off vs on, bit for bit, plus trace-replay time per call.

kv_step: paged_kv_step (split kernel, DSV41_KVSTEP_SPLIT=4) with page-table rows of the rel8 1M max context (8194 pages), rows T = 4 / 6 / 8 /
    12 / 16 / 24 (users of nq = 4 or 6 consecutive rows), ratio kinds 0 / 1 / 2 (latent write on the owner kinds), positions from 8k to 1M.
    Variants: stock, DSV41_KVSTEP_PTPREFIX=1, DSV41_L4_RANGES=1, both, both + DSV41_L4_KVSPLIT=8, DSV41_L4_KVFAST=1,
    all three, all three + split 8. Compared: the index rows and the whole pool.
sdpa2: sparse_sdpa_v2 as the decode calls it (k_chunk 128, G 5, W 4, output in L1) at T = 4 / 6 / 8 / 12 / 16 / 24 with realistic index rows
    (window + page-scattered picks, tests/test_sdpa2_bench.py). Variants: stock, DSV41_L4_RANGES=1,
    DSV41_SDPA2_NORTA=1 alone / with ranges. Compared: the written head rows 0..8.
qk_heads: the q / kv RoPE + head split before the kv step at T = 4 / 6 / 8 / 12 / 16; variants: stock, DSV41_L4_RANGES=1, DSV41_L4_QKH=1, both.
ids_sort: the ascending sort of the selected ids (DSV41_OL_IDS_BM=1) at R = 4 / 8 / 16 / 24 rows, max_id 2080 (8k bucket) / 65568 / 262240 (1M
    bucket: the radix sort in stock), full and partly valid rows; variants: stock, DSV41_L4_IDSF=1. Compared: the whole output, and against torch.
rope_concat: the post-SDPA glue as the decode calls it (9 head rows, compact skinny layout for T <= 16, SDPA output in L1) at the same T;
    variants: stock, DSV41_L4_RC=1, DSV41_OL_POSTBCAST=1 (the otherlayers broadcast path, T = 12 only). Compared: every element the op writes.
Env: DECFUSE_K (calls per trace, default 32), DECFUSE_REPS (default 20), DECFUSE_ONLY (kv_step,sdpa2,rope_concat,qk_heads,ids_sort),
DECFUSE_OUT (json results).
"""

import json
import os
import random
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_sdpa2_bench import R_POOL, make_idx
from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
from models.demos.blackhole.deepseek_v41_flash.tt import attn_pre as AP
from models.demos.blackhole.deepseek_v41_flash.tt import indexer as IX
from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
from ttnn import _ttnn

K = int(os.environ.get("DECFUSE_K", "32"))
REPS = int(os.environ.get("DECFUSE_REPS", "20"))
ONLY = os.environ.get("DECFUSE_ONLY", "kv_step,sdpa2,rope_concat,qk_heads,ids_sort").split(",")
OUT = os.environ.get("DECFUSE_OUT", "")
MAX_CTX = 1048832  # rel8 DSV41_SPEC_MAX_CTX
TS = [(4, 4), (6, 6), (8, 4), (12, 6), (16, 4), (24, 6)]  # (rows T, rows per user nq): B=4 / 8 / 16 at k = 3 / 5
PARAMS = [pytest.param({"l1_small_size": 16384, "trace_region_size": 200_000_000}, id="t")]


def _log(m):
    print(m, flush=True)


def _down(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _bits(t):
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.to(torch.int64)


def _cmp(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    d = int((_bits(a) != _bits(b)).sum().item())
    return "bit-exact" if d == 0 else f"{d} of {a.numel()} differ"


def _ops():
    return int(_ttnn.get_device_operation_id())


def _trace_time(md, fn):
    """fn captured K times in one trace: (us per call, programs per call)."""
    o0 = _ops()
    fn()
    ttnn.synchronize_device(md)
    progs = _ops() - o0
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(K):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    us = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(REPS):
            ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        us.append((time.perf_counter() - t) / REPS / K * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(us), progs


class _Env:
    def __init__(self, kv):
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _up(md, t, dt, lay):
    return ttnn.from_torch(
        t,
        device=md,
        dtype=dt,
        layout=lay,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )


KV_VARIANTS = [
    ("stock", {}),
    ("ptprefix", {"DSV41_KVSTEP_PTPREFIX": "1"}),
    ("ranges", {"DSV41_L4_RANGES": "1"}),
    ("both", {"DSV41_KVSTEP_PTPREFIX": "1", "DSV41_L4_RANGES": "1"}),
    ("both_split8", {"DSV41_KVSTEP_PTPREFIX": "1", "DSV41_L4_RANGES": "1", "DSV41_L4_KVSPLIT": "8"}),
    ("kvfast", {"DSV41_L4_KVFAST": "1"}),
    ("all", {"DSV41_KVSTEP_PTPREFIX": "1", "DSV41_L4_RANGES": "1", "DSV41_L4_KVFAST": "1"}),
    (
        "all_split8",
        {"DSV41_KVSTEP_PTPREFIX": "1", "DSV41_L4_RANGES": "1", "DSV41_L4_KVFAST": "1", "DSV41_L4_KVSPLIT": "8"},
    ),
]
S2_VARIANTS = [
    ("stock", {}),
    ("ranges", {"DSV41_L4_RANGES": "1"}),
    ("norta", {"DSV41_SDPA2_NORTA": "1"}),
    ("ranges_norta", {"DSV41_L4_RANGES": "1", "DSV41_SDPA2_NORTA": "1"}),
]


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_l4_one_chip(mesh_device):
    md = mesh_device
    os.environ.setdefault("DSV41_KVSTEP_SPLIT", "4")
    os.environ.setdefault("DSV41_SDPAOUT_L1", "1")
    os.environ.setdefault("DSV41_SKINNY_XL1", "1")
    os.environ.setdefault("DSV41_OL_IDS_BM", "1")
    res = {"kv_step": [], "sdpa2": [], "rope_concat": [], "qk_heads": [], "ids_sort": []}
    bad = []
    g = torch.Generator().manual_seed(5)
    rnd = random.Random(5)
    maxp = -(-MAX_CTX // P.PAGE_TOKENS)
    if "kv_step" in ONLY:
        npages, ring = 64, 160
        for T, nq in TS:
            U = T // nq
            total = npages * P.PAGE_ROWS + U * ring
            base_pool = (torch.randn(1, 1, total, 512, generator=g) * 0.5).to(torch.float8_e4m3fn).float()
            pt_h = torch.randint(0, npages, (U, maxp), generator=g, dtype=torch.int32)
            kv_h = torch.randn(1, T, 9, 512, generator=g).to(torch.bfloat16)
            lat_h = torch.randn(1, 1, T, 512, generator=g).to(torch.bfloat16)
            pt = _up(md, pt_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            kv = _up(md, kv_h, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            lat = _up(md, lat_h, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            # the last base keeps every row below the table's end (users at +37 u: a row at or past MAX_CTX looks up a page past the table)
            for p0 in (8000, 70011, 524287, MAX_CTX - 1 - 37 * (U - 1) - nq):
                pos_h = torch.tensor([p0 + 37 * u + j for u in range(U) for j in range(nq)], dtype=torch.int32)
                pos = _up(md, pos_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                for ratio, src in ((0, 2), (2, 2), (2, 14), (1, 20)):
                    has_lat = ratio > 0 and src in (2, 14)
                    ids = None
                    if ratio:
                        rows = []
                        for p in pos_h.tolist():
                            N = (p + 1) // ratio
                            sel = sorted(rnd.sample(range(N), 512)) if N > 512 else []
                            rows.append(sel + [0xFFFFFFFF] * (512 - len(sel)))
                        ids = _up(
                            md,
                            torch.tensor(rows, dtype=torch.int64).to(torch.int32).reshape(T, 1, 1, 512),
                            ttnn.uint32,
                            ttnn.ROW_MAJOR_LAYOUT,
                        )
                    topk = 640 if ratio else 128
                    outs = {}
                    for name, env in KV_VARIANTS:
                        with _Env(env):
                            pool = _up(md, base_pool, ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                            call = lambda: P.paged_kv_step(
                                pool,
                                kv,
                                lat if has_lat else None,
                                pos,
                                pt,
                                ids,
                                ring_base=npages * P.PAGE_ROWS,
                                layer_key=3,
                                ratio=ratio,
                                src_off=P.SRC_OFF[src],
                                topk_out=topk,
                                ring_rows=ring,
                                nq=nq,
                            )
                            idx = call()
                            got = (_down(idx).clone(), _down(ttnn.typecast(pool, ttnn.bfloat16)).clone())
                            us, progs = _trace_time(md, call) if p0 in (8000, 70011, 524287) else (None, None)
                        outs[name] = got
                        r = dict(T=T, nq=nq, p0=p0, ratio=ratio, src=src, variant=name, us=us, progs=progs)
                        if name != "stock":
                            r["idx"] = _cmp(got[0], outs["stock"][0])
                            r["pool"] = _cmp(got[1], outs["stock"][1])
                            if r["idx"] != "bit-exact" or r["pool"] != "bit-exact":
                                bad.append(r)
                        res["kv_step"].append(r)
                        _log(f"DECFUSE_L4 kv_step {json.dumps(r)}")
    if "sdpa2" in ONLY:
        kv_t = (torch.randn(1, 1, R_POOL, 512, generator=g) * 0.5).to(torch.float8_e4m3fn)
        pool = _up(md, kv_t.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
        sink = _up(md, torch.randn(1, 1, 1, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        for T, nq in TS:
            idx_t = make_idx(T, nq, g, "full")
            idx = _up(md, idx_t.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            q = _up(md, torch.randn(1, T, 32, 512, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            outs = {}
            for name, env in S2_VARIANTS:
                with _Env(env):
                    call = lambda: S2.sparse_sdpa_v2(q, pool, idx, 512, 512**-0.5, 128, 5, ckc, sink, W=4)
                    o = call()
                    got = _down(o)[:, :9].clone()
                    us, progs = _trace_time(md, call)
                outs[name] = got
                r = dict(T=T, nq=nq, variant=name, us=us, progs=progs)
                if name != "stock":
                    r["out"] = _cmp(got, outs["stock"])
                    if r["out"] != "bit-exact":
                        bad.append(r)
                res["sdpa2"].append(r)
                _log(f"DECFUSE_L4 sdpa2 {json.dumps(r)}")
    if "sdpa2x" in ONLY:
        # not bit-exact by construction (another key split or fidelity reorders the online softmax / the products): us per call, and
        # PCC + max abs error of the 9 written heads against stock and against a float64 reference (tests/test_sdpa2_bench.py torch_ref)
        from models.demos.blackhole.deepseek_v41_flash.tests.test_sdpa2_bench import torch_ref

        kv_t = (torch.randn(1, 1, R_POOL, 512, generator=g) * 0.5).to(torch.float8_e4m3fn)
        pool = _up(md, kv_t.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
        sink_t = torch.randn(1, 1, 1, 32, generator=g).to(torch.bfloat16)
        sink = _up(md, sink_t, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        ck = {
            f: ttnn.init_device_compute_kernel_config(
                md.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, f),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            for f in ("HiFi4", "HiFi3", "HiFi2")
        }
        X = [("stock", 5, 128, "HiFi4"), ("g10k64", 10, 64, "HiFi4"), ("g20k32", 20, 32, "HiFi4"), ("hifi3", 5, 128, "HiFi3"),
             ("hifi2", 5, 128, "HiFi2"), ("g10k64_hifi2", 10, 64, "HiFi2")]  # fmt: skip

        def _pcc(a, b):
            a, b = a.flatten().double(), b.flatten().double()
            return float((a - a.mean()) @ (b - b.mean()) / ((a - a.mean()).norm() * (b - b.mean()).norm() + 1e-30))

        for T, nq in TS:
            idx_t = make_idx(T, nq, g, "full")
            idx = _up(md, idx_t.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            q_t = torch.zeros(1, T, 32, 512)
            q_t[:, :, :9] = torch.randn(1, T, 9, 512, generator=g) * 2
            q_t = q_t.to(torch.bfloat16)
            q = _up(md, q_t, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            ref = torch_ref(q_t[0].float(), kv_t.float()[0, 0], idx_t, sink_t.flatten(), 512**-0.5)[
                :, :9
            ]  # [T,9,512]
            outs = {}
            for name, G, kc, fid in X:
                if T * G > 130 or (G > 5 and -(-640 // kc) > 2 * min(G, 130 // T)):
                    continue
                with _Env({"DSV41_SDPAOUT_L1": "1"}):
                    call = lambda: S2.sparse_sdpa_v2(q, pool, idx, 512, 512**-0.5, kc, G, ck[fid], sink, W=4)
                    try:
                        o = call()
                    except Exception as e:  # a split the kernel does not support: report it, keep going
                        _log(f"DECFUSE_L4 sdpa2x {json.dumps(dict(T=T, variant=name, error=str(e)[:200]))}")
                        continue
                    got = _down(o)[0, :9].permute(1, 0, 2).float().clone()  # [T,9,512]
                    us, progs = _trace_time(md, call)
                outs[name] = got
                r = dict(T=T, nq=nq, variant=name, G=G, k_chunk=kc, fid=fid, us=us, progs=progs,
                         pcc_ref=_pcc(got, ref), maxerr_ref=float((got - ref).abs().max()))  # fmt: skip
                if name != "stock":
                    r["vs_stock"] = _cmp(got, outs["stock"])
                    r["pcc_stock"] = _pcc(got, outs["stock"])
                res.setdefault("sdpa2x", []).append(r)
                _log(f"DECFUSE_L4 sdpa2x {json.dumps(r)}")
    if "rope_concat" in ONLY:
        NH = 9
        for T, _ in TS:
            compact = T <= 16
            o = ttnn.from_torch(
                torch.randn(1, 32, T, 512, generator=g).to(torch.bfloat16),
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )
            cs = [
                _up(
                    md,
                    (torch.rand(1, T, 1, 512, generator=g) * 2 - 1).to(torch.bfloat16),
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                )
                for _ in range(2)
            ]
            if compact:  # the bytes the op writes: row t & 7 of both faces of tiny tile (t >> 3) * 160 + h * 16 + k
                idx = []
                for t in range(T):
                    for h in range(NH):
                        for k in range(16):
                            flat = (((t >> 3) * AF.COMPACT_KSTRIDE + h * 16 + k) * 512 + (t & 7) * 32) // 2
                            idx += list(range(flat, flat + 16)) + list(range(flat + 128, flat + 144))
                sel = torch.tensor(idx)
                written = lambda x: x.flatten()[sel]
            else:
                written = lambda x: x[..., :T, :]
            outs = {}
            for name, env in [
                ("stock", {}),
                ("rc_fast", {"DSV41_L4_RC": "1"}),
                ("postbcast", {"DSV41_OL_POSTBCAST": "1"}),
            ]:
                with _Env(env):
                    call = lambda: AF.rope_concat(o, cs[0], cs[1], T, NH, compact=compact)
                    got = written(_down(call())).clone()
                    us, progs = _trace_time(md, call)
                outs[name] = got
                r = dict(T=T, compact=compact, variant=name, us=us, progs=progs)
                if name != "stock":
                    r["out"] = _cmp(got, outs["stock"])
                    if r["out"] != "bit-exact":
                        bad.append(r)
                res["rope_concat"].append(r)
                _log(f"DECFUSE_L4 rope_concat {json.dumps(r)}")
    if "qk_heads" in ONLY:
        for T, _ in TS:
            if T > 16:  # T = 24 takes the multi-op attention front
                continue
            kvn, q, ch, sh = [
                _up(md, torch.randn(*shp, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                for shp in ((1, 1, T, 512), (1, 1, T, 4096), (1, T, 1, 512), (1, T, 1, 512))
            ]
            outs = {}
            for name, env in [
                ("stock", {}),
                ("ranges", {"DSV41_L4_RANGES": "1"}),
                ("qkh", {"DSV41_L4_QKH": "1"}),
                ("both", {"DSV41_L4_RANGES": "1", "DSV41_L4_QKH": "1"}),
            ]:
                with _Env(env):
                    call = lambda: AP.qk_heads(kvn, q, ch, sh, T)
                    got = _down(call()).clone()
                    us, progs = _trace_time(md, call)
                outs[name] = got
                r = dict(T=T, variant=name, us=us, progs=progs)
                if name != "stock":
                    r["out"] = _cmp(got, outs["stock"])
                    if r["out"] != "bit-exact":
                        bad.append(r)
                res["qk_heads"].append(r)
                _log(f"DECFUSE_L4 qk_heads {json.dumps(r)}")
    if "ids_sort" in ONLY:
        for R in (4, 8, 16, 24):
            for max_id in (2080, 65568, 262240):
                for nvalid in (512, 300):
                    rows, ref = [], []
                    for r in range(R):
                        sel = rnd.sample(range(max_id), nvalid if r % 3 else 512)
                        ref.append(sorted(sel) + [0xFFFFFFFF] * (512 - len(sel)))
                        rows.append(sel + [0xFFFFFFFF] * (512 - len(sel)))  # score order: unsorted
                    ids = _up(
                        md,
                        torch.tensor(rows, dtype=torch.int64).to(torch.int32).reshape(R, 1, 1, 512),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    )
                    want = torch.tensor(ref, dtype=torch.int64).reshape(R, 1, 1, 512)
                    outs = {}
                    for name, env in [("stock", {}), ("idsf", {"DSV41_L4_IDSF": "1"})]:
                        with _Env(env):
                            call = lambda: IX.ids_sort(ids, max_id)
                            got = _down(call()).clone()
                            us, progs = _trace_time(md, call)
                        outs[name] = got
                        r = dict(R=R, max_id=max_id, nvalid=nvalid, variant=name, us=us, progs=progs)
                        r["torch"] = bool(torch.equal(got.to(torch.int64) & 0xFFFFFFFF, want))
                        if name != "stock":
                            r["out"] = _cmp(got, outs["stock"])
                            if r["out"] != "bit-exact" or not r["torch"]:
                                bad.append(r)
                        res["ids_sort"].append(r)
                        _log(f"DECFUSE_L4 ids_sort {json.dumps(r)}")
    if OUT:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "decfuse_l4.json"), "w") as f:
            json.dump(res, f, indent=1)
    assert not bad, f"not bit-exact: {bad}"

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""v2 of ``run_rows_pcc.py`` (v1 ran in window W1, 2026-12-09 10:23Z, and is never edited).  Differences, all pre-registered in ``b-p4/p4_eval_v2.py`` BEFORE any rerun:
  * W1 was recorded FAIL on G1 because v1 recorded the rows pass's selection for the padded query rows of the last chunk (position 15999: ``range(blk.n)``) but the composite pass's for the real rows only (``range(t_)``): ``rows_missing = 1`` on a
    correct implementation.  v2 records real rows only, in both passes, and gates the expected row set explicitly.
  * the selection is recorded for EVERY user and for the dense rows (< 2048) too, and checked against a CPU reference (``qsa_rows.row_set_violation``: causal, tail present, 512 whole blocks, dense rows exactly 0..p) in addition to R vs C.
  * the written-state gate compares only the pool slots the plans write (``[:live]``): 14 of the 16 slots are never written and diluted v1's 0.9999 bar 8-fold.
  * ``--out`` must not exist (events append).
P4 gate (ONE chip via chips.sh): the QSA prefill ROWS path (``QsaPrefill(rows=True)``: sparse_sdpa index rows) vs the SHIPPED COMPOSITE (``rows=False``: prefill mask tables + masked dense SDPA) on the existing static build.

Same layer, same weights, same hidden streams, same pool shape; four passes, each on a FRESH chain (the pool of one pass never feeds the next):
  C   composite (the shipped path, expand='repeat', P0 per-chunk table free)         R   rows, default sub-block height          Rs  rows, ``--sub`` rows per sub-block (invariance)          Rr  rows again (determinism)
Every user slot is prefilled in the chunk plan given for it (``--plans "a,b,c;d,e"``: one plan per user; chunk starts must be 32-aligned for the rows path); the layer output of every real token row is compared.
Events (JSON lines, gates in ``b-p4/p4_eval_v1.py``): init, pass (secs, peak DRAM delta per bank, per-step marks, program-cache entries), chunk (secs), selection (R vs C: Jaccard of the token set of every sparse row of user 0),
compare (PCC all / per user / min token row / dense-row vs sparse-row split / max abs diff / bit-equal fraction), state (K / V / index blocks / ring: bit-equal fraction between passes).
Run:  chips.sh run <task> -- python tests/perf/qsa/run_rows_pcc.py --out F --ksplit 0   (cwd = the tree whose build is in use; see b-p4/p4_window_v1.sh)."""
import argparse
import json
import os
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--plans", default="4096,4096,4096,3711;1024,3072,4096,4096,3711")
ap.add_argument("--ksplit", type=int, default=0)  # 1 = the pool is the K-split chain's 544-wide [V|1|K] row (B=4 build)
ap.add_argument("--sub", type=int, default=256)  # rows per sub-block of pass Rs (multiple of 32)
ap.add_argument("--passes", default="C,R,Rs,Rr")
ap.add_argument(
    "--sdpa_chunk", type=int, default=64
)  # the shipped launch: QWEN4_PF_SDPA_CHUNK=64, QWEN4_PF_MASK_CHUNKS=64,64
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--layer", type=int, default=3)
ap.add_argument("--users", type=int, default=16)  # pool slots of the chain (the fast chain wants a full tile of lanes)
ap.add_argument("--cap", type=int, default=0)
ap.add_argument("--keep", type=int, default=1)  # 1 = save the C / R outputs (bf16) next to --out
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: events append, a reused output would mix two runs"
torch.set_num_threads(1)
plans = [[int(x) for x in p.split(",")] for p in a.plans.split(";")]
live, total = len(plans), sum(plans[0])
assert all(sum(p) == total for p in plans), "every user's plan must cover the same prompt length"
cap = a.cap or -(-(total + 40) // 128) * 128
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))  # noqa: E731

w, cfg = qd.load_weights(a.layer)
geom = cfg.per_chip(4).qsa
ws = w.chip_shard(geom, 0)
H, ROW0 = ws.dims.hidden_size, 0
cos, sin = qd.rope_table_cfg(ws.dims, cap + 8)
g = torch.Generator().manual_seed(a.seed)
X = torch.empty(live, total, H)
X[:, 0] = torch.randn(live, H, generator=g)
for t_ in range(1, total):  # AR(1) streams, unit variance (run_prefill_pcc)
    X[:, t_] = 0.9 * X[:, t_ - 1] + (1 - 0.81) ** 0.5 * torch.randn(live, H, generator=g)
X = X.bfloat16()
CK = dict(
    fused=True,
    sdpa_chunk=96,
    kv_mode="row",
    idx_tail=True,
    sel_pipe=True,
    post_tiles=2,
    seg_mask=True,
    mt_live=True,
    mask_out=True,
)
shape = QsaShape.from_dims(ws.dims, users=a.users, ctx=cap, pad_to=2112)
dev = open_dev()
rec(
    dict(
        event="init",
        driver="v2",
        plans=plans,
        total=total,
        cap=cap,
        ksplit=a.ksplit,
        sub=a.sub,
        passes=a.passes,
        sdpa_chunk=a.sdpa_chunk,
        layer=a.layer,
        block_rows=shape.block_rows,
    )
)
for p in plans:  # host replay of every op precondition: a violation is a TT_FATAL that kills the process
    p0 = 0
    for t_ in p:
        for rows in (False, True):
            why = qpf.chunk_violation(p0, t_, cap, rows=rows, sdpa_chunk=a.sdpa_chunk)
            assert why is None, (p0, t_, rows, why)
        p0 += t_


class Mem:
    """DRAM bytes per bank sampled at the points where the pass holds the most (after every step, after top-k with the score block alive, after the SDPA)."""

    def __init__(self):
        self.base = persist_guard.dram_bytes(dev)
        self.peak, self.at = 0, {}

    def mark(self, tag):
        b = persist_guard.dram_bytes(dev) - self.base
        self.at[tag] = max(self.at.get(tag, 0), b)
        self.peak = max(self.peak, b)


def hook(ns, name, mem, tag):
    orig = getattr(ns, name)

    def wrapped(*args, **kw):
        r = orig(*args, **kw)
        mem.mark(tag)
        return r

    setattr(ns, name, wrapped)
    return lambda: setattr(ns, name, orig)


def snapshot(chain, n_tok):
    nb = n_tok // 4
    whole = ttnn.to_torch(chain.kv)[0].float()
    return dict(
        kv=ksp.strip_ones(whole[:, :n_tok]),
        idx=ttnn.to_torch(chain.idx)[:, 0, :nb].float(),
        ring=ttnn.to_torch(chain.ring)[0, :, :4].float(),
    )


def rows_sets(u, p0, t_, cap, blocks):
    """{(user, position): sorted token positions} of the REAL rows of one rows-path chunk, from the index rows every block handed to sparse_sdpa (static slab: row = user * ctx + position)."""
    out = {}
    for blk, idx in blocks:
        ix = idx[0, 0].to(torch.int64) & 0xFFFFFFFF
        # real rows only: the padded rows of the last chunk have no composite counterpart (v1 recorded them: W1 G1)
        for i in range(min(blk.n, t_ - blk.a)):
            r_ = ix[i][ix[i] != 0xFFFFFFFF] - u * cap
            out[u, p0 + blk.a + i] = np.sort(r_.numpy()).astype(np.uint16)
    return out


def mask_sets(u, p0, t_, smask):
    """The same for the composite pass: ``smask`` [1, 1, tp, lk] is 0 where a key is selected AND visible; real rows only."""
    sm = smask[0, 0, :t_] == 0
    return {(u, p0 + i): np.flatnonzero(sm[i].numpy()).astype(np.uint16) for i in range(len(sm))}


def run_pass(name):
    rows = name != "C"
    sub = a.sub if name == "Rs" else None
    t0 = time.time()
    chain = QsaChipStock(dev, ws, shape, ROW0, ksplit=bool(a.ksplit), **CK)
    pre = QsaPrefill(
        dev, chain, ws, cos, sin, sdpa_chunk=a.sdpa_chunk, mask_chunks=(a.sdpa_chunk, a.sdpa_chunk), sparse=True, expand="repeat", glue="nlp", rows=rows, sub_rows=sub,
    )  # fmt: skip
    mem = Mem()
    undo = [
        hook(ttnn.experimental, "topk_large_indices", mem, "topk"),
        hook(ttnn.transformer, "sparse_sdpa", mem, "sparse_sdpa"),
        hook(ttnn.transformer, "scaled_dot_product_attention", mem, "sdpa"),
    ]
    out, sel = torch.zeros(total, live, H), {}
    try:
        for u, plan in enumerate(plans):
            p0 = 0
            pre.tap = ("rows",) if rows else ("smask",)  # the selection of every user (v2)
            for t_ in plan:
                xd = pre.upload(X[u, p0 : p0 + t_], p0)
                tc = time.perf_counter()
                steps = pre.steps(xd, u, p0, t_)
                mem.mark("prepare")
                for sname, fn in steps:
                    fn()
                    mem.mark(sname)
                od = pre.t.pop("out")
                pre._free(*list(pre.t))
                ttnn.synchronize_device(dev)
                secs = time.perf_counter() - tc
                out[p0 : p0 + t_, u] = ttnn.to_torch(od)[0, 0, :t_].float()
                if (
                    rows
                ):  # the token set of every REAL row (dense rows too) that this chunk ran through the sparse regime
                    sel.update(rows_sets(u, p0, t_, cap, pre.dbg.pop("rows", [])))
                elif "smask" in pre.dbg:
                    sel.update(mask_sets(u, p0, t_, pre.dbg.pop("smask")))
                pre.dbg.clear()
                rec(dict(event="chunk", pass_=name, user=u, p0=p0, t=t_, secs=round(secs, 4)))
                ttnn.deallocate(od)
                ttnn.deallocate(xd)
                pre.free_prepared()  # the server's end_chunk: tables (composite) / rows tables never outlive the chunk
                p0 += t_
        ttnn.synchronize_device(dev)
    finally:
        for f in undo:
            f()
    snap = snapshot(chain, total)
    try:
        progs = int(dev.num_program_cache_entries())
    except Exception:  # noqa: BLE001 - informational
        progs = -1
    rec(
        dict(
            event="pass",
            name=name,
            secs=round(time.time() - t0, 1),
            nan=bool(torch.isnan(out).any()),
            peak_delta_bytes_per_bank=mem.peak,
            marks={k: v for k, v in sorted(mem.at.items())},
            program_cache_entries=progs,
            rows=rows,
            sub=sub,
        )
    )
    pre.close()
    chain.close()
    return out, snap, sel


def rowpcc(x, y):
    x, y = x.double() - x.double().mean(-1, keepdim=True), y.double() - y.double().mean(-1, keepdim=True)
    den = x.norm(dim=-1) * y.norm(dim=-1)
    return torch.where(den > 0, (x * y).sum(-1) / den.clamp_min(1e-30), (x == y).all(-1).double())


def compare(tag, A, B):
    d = dict(
        event="compare",
        tag=tag,
        pcc_all=round(qd.pcc(A, B), 7),
        max_abs=float((A - B).abs().max()),
        bit_equal=round(float((A == B).float().mean()), 6),
    )
    per_user, row_min, dense_pcc, sparse_pcc, worst = [], 1.0, [], [], []
    for u in range(live):
        per_user.append(round(qd.pcc(A[:, u], B[:, u]), 7))
        rp = rowpcc(A[:, u], B[:, u])
        row_min = min(row_min, float(rp.min()))
        worst += [(u, int(i), round(float(rp[i]), 6)) for i in rp.argsort()[:3]]
    d.update(
        pcc_per_user=per_user,
        pcc_min_user=min(per_user),
        min_token_row_pcc=round(row_min, 6),
        worst_rows=sorted(worst, key=lambda x: x[2])[:6],
    )
    d.update(
        pcc_dense_rows=round(qd.pcc(A[: rw.DENSE_ROWS], B[: rw.DENSE_ROWS]), 7),
        pcc_sparse_rows=round(qd.pcc(A[rw.DENSE_ROWS :], B[rw.DENSE_ROWS :]), 7),
    )
    rec(d)


def expected_rows(plan):
    """Positions of the rows that run the sparse regime (chunk end beyond the dense regime): the rows both passes must have recorded."""
    out, p0 = [], 0
    for t_ in plan:
        if p0 + t_ > qpf.DENSE_CTX:
            out += range(p0, p0 + t_)
        p0 += t_
    return out


def selection_event(u, plan, sa, sb):
    exp = expected_rows(plan)
    ka, kb = {p for (uu, p) in sa if uu == u}, {p for (uu, p) in sb if uu == u}
    common = [p for p in exp if p in ka and p in kb]
    jac, dense = [], []
    for p in common:
        x, y = sa[u, p].astype(np.int64), sb[u, p].astype(np.int64)
        i = np.intersect1d(x, y).size
        jac.append(i / max(1, x.size + y.size - i))
        dense.append(p < rw.DENSE_ROWS)
    jac, dense = np.array(jac), np.array(dense, dtype=bool)
    bad = {}
    for tag, sel in (("C", sa), ("R", sb)):
        why = [(p, rw.row_set_violation(p, sel[u, p])) for p in common]
        why = [(p, w) for p, w in why if w]
        bad[tag] = (len(why), f"{why[0][0]}: {why[0][1]}" if why else None)
    ex = lambda m: round(float((jac[m] == 1.0).mean()), 6) if m.any() else None  # noqa: E731
    rec(
        dict(
            event="selection",
            schema=2,
            user=u,
            n_expected=len(exp),
            n_common=len(common),
            missing_C=len(set(exp) - ka),
            missing_R=len(set(exp) - kb),
            extra_C=len(ka - set(exp)),
            extra_R=len(kb - set(exp)),
            n_dense=int(dense.sum()),
            n_sparse=int((~dense).sum()),
            mean_jaccard=round(float(jac.mean()), 6) if jac.size else None,
            min_jaccard=round(float(jac.min()), 6) if jac.size else None,
            exact_frac_sparse=ex(~dense),
            exact_frac_dense=ex(dense),
            n_selected_composite=round(float(np.mean([sa[u, p].size for p in common if p >= rw.DENSE_ROWS] or [0])), 3),
            n_selected_rows=round(float(np.mean([sb[u, p].size for p in common if p >= rw.DENSE_ROWS] or [0])), 3),
            ref_bad_C=bad["C"][0],
            ref_bad_R=bad["R"][0],
            ref_first_bad_C=bad["C"][1],
            ref_first_bad_R=bad["R"][1],
        )
    )


def state_cmp(tag, A, B):
    rec(
        dict(
            event="state",
            tag=tag,
            **{f"bit_equal_{k}": round(float((A[k] == B[k]).float().mean()), 6) for k in ("kv", "idx", "ring")},
            **{
                f"bit_equal_{k}_live": float((A[k][:live] == B[k][:live]).float().mean()) for k in ("kv", "idx", "ring")
            },
            **{f"absmax_{k}": float((A[k] - B[k]).abs().max()) for k in ("kv", "idx", "ring")},
        )
    )


res = {}
for name in a.passes.split(","):
    res[name] = run_pass(name)
    if a.keep and name in ("C", "R"):
        torch.save(res[name][0].bfloat16(), f"{a.out}.{name}.out.pt")
if "C" in res and "R" in res:
    compare("R_vs_C", res["C"][0], res["R"][0])
    state_cmp("R_vs_C", res["C"][1], res["R"][1])
    for u, plan in enumerate(plans):
        selection_event(u, plan, res["C"][2], res["R"][2])
if "R" in res and "Rs" in res:
    compare("Rs_vs_R", res["R"][0], res["Rs"][0])
if "R" in res and "Rr" in res:
    compare("Rr_vs_R", res["R"][0], res["Rr"][0])
rec(dict(event="done", passes=list(res)))
ttnn.close_mesh_device(dev)

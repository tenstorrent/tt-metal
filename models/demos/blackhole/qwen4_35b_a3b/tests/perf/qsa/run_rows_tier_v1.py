# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 window W3 driver (ONE chip via chips.sh): the QSA prefill ROWS path (``QsaPrefill(rows=True)``: sparse_sdpa index rows) at the 16K / 32K / 64K / 128K tiers on the existing static build.
There is no composite reference above 16K (the [tp, lk] mask tables are 1.35 GB per chunk at 128K and BLK_COLS is 4096), so the gates (``b-p4/p4_eval_v3.py``, pre-registered before the run) are about the
properties a correct rows path must have at any width:
  * the cell completes: every stock op of the pipeline, the K / V / index writers and the chain accept the tier's shapes (a TT_FATAL kills the process, rc != 0);
  * validity: every real row of both users (dense rows < 2048 included) is recorded once and satisfies the CPU reference (``qsa_rows.row_set_violation``: causal, tail present, 512 whole blocks, dense rows
    exactly 0..p);
  * determinism and sub-block invariance (Rr / Rs vs R): output PCC and selection exactness;
  * invariance across chunk plans: both users get the SAME hidden stream but different chunk boundaries (user 0 at multiples of 4096, user 1 shifted by 1024), so their selections and layer outputs must agree
    (up to bf16 noise: bound taken from the same-window 16K control cell of the same driver);
  * memory (peak DRAM delta per chip against the W0-based 0.5 GiB prefill-transient budget) and time (seconds per chunk-layer; the composite control comes from the v2 driver in the same window).
Passes (fresh chain each): R rows (default sub-block height), Rs rows with ``--sub`` rows per sub-block, Rr rows again.  Pool format: ``--ksplit 0`` plain 512-wide (K0, B=16: ``--users 8`` per chip) or 1 =
K-split 544-wide (K1, B=4: ``--users 2`` per chip), the W0 mapping (users per chip = B / 2).  ``--tier T`` (a multiple of 4096): prompt T - 1 tokens, slot T + 128 rows (``tier_stats.tier_plans``).
Events (JSON lines): init, chunk (secs per chunk-layer), pass (secs, peak DRAM per bank, program-cache entries), sel_check (per pass and user: CPU reference), sel_cmp (Rs_vs_R, Rr_vs_R per user; U1_vs_U0 of R), compare
(Rs_vs_R, Rr_vs_R, U1_vs_U0 of R: output PCC), done.
Run:  chips.sh run <task> -- python tests/perf/qsa/run_rows_tier_v1.py --out F --tier 32768 --ksplit 0 --users 8   (cwd = the tree whose build is in use; see b-p4/p4_window_v3.sh)."""
import argparse
import json
import os
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats as ts
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument(
    "--tier", type=int, required=True
)  # max_model_len of the cell: prompt tier - 1, slot tier + 128 (a multiple of 4096, >= 16384)
ap.add_argument(
    "--ksplit", type=int, default=0
)  # 1 = the pool is the K-split chain's 544-wide [V|1|K] row (the B=4 build)
ap.add_argument(
    "--users", type=int, default=0
)  # pool slots of the chain = users per chip = B / 2 (W0): 8 for the plain B=16 build, 2 for the K-split B=4 build
ap.add_argument("--sub", type=int, default=256)  # rows per sub-block of pass Rs (multiple of 32)
ap.add_argument("--passes", default="R,Rs,Rr")
ap.add_argument(
    "--sdpa_chunk", type=int, default=64
)  # the shipped launch: QWEN4_PF_SDPA_CHUNK=64, QWEN4_PF_MASK_CHUNKS=64,64
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--layer", type=int, default=3)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: events append, a reused output would mix two runs"
assert a.users >= 2, "--users: the pool slots of the chain (both live users need a slot)"
torch.set_num_threads(1)
plans = ts.tier_plans(a.tier)
live, total, cap = len(plans), sum(plans[0]), ts.slot_cap(a.tier)
assert all(sum(p) == total for p in plans) and total == a.tier - 1
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))  # noqa: E731

w, cfg = qd.load_weights(a.layer)
geom = cfg.per_chip(4).qsa
ws = w.chip_shard(geom, 0)
H, ROW0 = ws.dims.hidden_size, 0
cos, sin = qd.rope_table_cfg(ws.dims, cap + 8)
g = torch.Generator().manual_seed(a.seed)
x0 = torch.empty(total, H)
x0[0] = torch.randn(H, generator=g)
for t_ in range(
    1, total
):  # one AR(1) stream, unit variance (run_prefill_pcc); BOTH users get it: only their chunk boundaries differ
    x0[t_] = 0.9 * x0[t_ - 1] + (1 - 0.81) ** 0.5 * torch.randn(H, generator=g)
X = x0.bfloat16().unsqueeze(0).repeat(live, 1, 1)
del x0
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
        driver="v3",
        tier=a.tier,
        plans=plans,
        total=total,
        cap=cap,
        ksplit=a.ksplit,
        users=a.users,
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
        why = qpf.chunk_violation(p0, t_, cap, rows=True, sdpa_chunk=a.sdpa_chunk)
        assert why is None, (p0, t_, why)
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


def run_pass(name):
    sub = a.sub if name == "Rs" else None
    t0 = time.time()
    chain = QsaChipStock(dev, ws, shape, ROW0, ksplit=bool(a.ksplit), **CK)
    pre = QsaPrefill(
        dev, chain, ws, cos, sin, sdpa_chunk=a.sdpa_chunk, mask_chunks=(a.sdpa_chunk, a.sdpa_chunk), sparse=True, expand="repeat", glue="nlp", rows=True, sub_rows=sub,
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
            pre.tap = ("rows",)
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
                sel.update(
                    ts.rows_sets(u, p0, t_, cap, pre.dbg.pop("rows", []))
                )  # the token set of every REAL row that ran the sparse regime
                pre.dbg.clear()
                rec(dict(event="chunk", pass_=name, user=u, p0=p0, t=t_, secs=round(secs, 4)))
                ttnn.deallocate(od)
                ttnn.deallocate(xd)
                pre.free_prepared()  # the server's end_chunk: the rows tables never outlive the chunk
                p0 += t_
        ttnn.synchronize_device(dev)
    finally:
        for f in undo:
            f()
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
            rows=True,
            sub=sub,
        )
    )
    pre.close()
    chain.close()
    for u, plan in enumerate(plans):
        rec(dict(event="sel_check", pass_=name, **ts.check_sets(plan, u, sel)))
    return out, sel


def cmp_passes(tag, A, B):
    """Output agreement of two passes (all users) and the selection of every user."""
    rec(dict(event="compare", tag=tag, **ts.out_compare(A[0], B[0])))
    for u, plan in enumerate(plans):
        rec(dict(event="sel_cmp", tag=tag, user=u, **ts.compare_sets(plan, u, A[1], plan, u, B[1])))


res = {}
for name in a.passes.split(","):
    res[name] = run_pass(name)
    if name != "R" and "R" in res:  # compared right away: only R is kept
        cmp_passes(f"{name}_vs_R", res["R"], res[name])
        del res[name]
if "R" in res:  # the same tokens through different chunk boundaries (user 0 vs user 1)
    out, sel = res["R"]
    rec(dict(event="compare", tag="U1_vs_U0", **ts.out_compare(out[:, 0], out[:, 1])))
    rec(dict(event="sel_cmp", tag="U1_vs_U0", user=1, **ts.compare_sets(plans[0], 0, sel, plans[1], 1, sel)))
rec(dict(event="done", passes=a.passes.split(",")))
ttnn.close_mesh_device(dev)

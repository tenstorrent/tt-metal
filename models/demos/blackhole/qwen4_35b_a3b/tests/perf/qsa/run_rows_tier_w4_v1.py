# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 window W4 driver (ONE chip via chips.sh): the QSA prefill ROWS path (``QsaPrefill(rows=True)``: sparse_sdpa index rows) at tiers 16384 .. 1048576, ONE layer, static slots: the W3 driver (``run_rows_tier_v1.py``,
frozen) with a LIGHT recorder, so that 256K / 512K / 1M fit the host (W3 kept every token set and three 2.1-17 GB outputs: 50-100 GB at 1M; this driver keeps the stream and the outputs of pass R on DISK (RowFile) and is bounded by the chain's own pool init (``QsaChipStock`` zeros the pool on the host: float32 + bf16 = 3 x the pool, 26 GB at B = 16 / 1M) at 1M, gate H1 <= 30 GB).
What is the same as W3: the cell design (``--tier T`` prompt T - 1 tokens, slot T + 128 rows; ``--ksplit`` / ``--users`` = the W0 mapping, users per chip = B / 2), the stream (``tier_stats_w4.ar1_stream`` is bit-identical to
the W3 loop for the same seed), the chunk plans (``tier_stats.tier_plans``: user 0 on the 4096 grid, user 1 = 1024 + 4096-row chunks + 3071, every chunk start off user 0's grid), the passes R (default sub-block),
Rs (``--sub`` rows per sub-block) and Rr (R again), each on a fresh chain, the host replay of every chunk precondition before any op, the memory marks and the per-chunk device seconds.
What is new:
  * the second driven user sits in the HIGHEST pool slot (``--slots`` default ``0,users-1``): at 1M with 8 users the flat pool row reaches 7 x 1,048,704 + 1,048,575 = 8.39M (W3 drove slots 0 and 1 only);
  * recorder: per real row a 4 x uint64 digest of its token set (count, sum, sum of squares, xor of a mixed hash); the CPU reference ``qsa_rows.row_set_violation`` on EVERY row of pass R (both users) and, in the other passes, on every row whose digest differs from R's
    (so every row of every pass is either reference-checked or equal to a reference-checked row of R); the sorted sets of a 1 / 97 row sample for the Jaccard; the other passes are compared to R by digest and by streaming output statistics (``OutAcc``, no second copy of the outputs);
  * pass R writes the bf16 outputs of both users to disk (``<out>.rout<u>.bin``, deleted at the end; the stream is ``<out>.x.bin``) and writes ``<out>.dig.npz`` (digests, coverage, and a 64-bit hash of every output row): the evaluator ties the prefix of this cell to the 128K control cell of the
    same window (same stream and plan prefix: addressing and width independence across tiers);
  * ``init`` carries ``max_flat_row``; every ``pass`` event carries the peak host RSS.
Events (JSON lines): init (driver "w4v1"), chunk, timing_wait / timing_go (only with --hold_ack: the window's quiet-hold handshake before pass Rr; ``t`` = wall seconds, ``ack`` = the window's answer), pass (``t`` = wall seconds at its end), sel_check (``ref_checked`` rows ran the CPU reference: every row of R, in the other passes the rows that differ from R), sel_cmp (Rs_vs_R, Rr_vs_R per user; U1_vs_U0 of R), compare (Rs_vs_R, Rr_vs_R, U1_vs_U0 of R), done.
Run:  chips.sh run <task> -- python tests/perf/qsa/run_rows_tier_w4_v1.py --out F.jsonl --tier 262144 --ksplit 0 --users 8   (cwd = the tree whose build is in use; see b-p4/p4_window_w4_v1.sh)."""
import argparse
import json
import os
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats as ts
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats_w4 as tw
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)  # <cell>.jsonl; the digests go to <cell>.dig.npz next to it
ap.add_argument(
    "--tier", type=int, required=True
)  # max_model_len of the cell: prompt tier - 1, slot tier + 128 (a multiple of 4096, >= 16384)
ap.add_argument(
    "--ksplit", type=int, default=0
)  # 1 = the pool is the K-split chain's 544-wide [V|1|K] row (the B=4 build)
ap.add_argument(
    "--users", type=int, default=0
)  # pool slots of the chain = users per chip = B / 2 (W0): 8 for the plain B=16 build, 2 for the K-split B=4 build
ap.add_argument("--slots", default="")  # the two driven pool slots, default 0,users-1 (the highest slot)
ap.add_argument("--sub", type=int, default=256)  # rows per sub-block of pass Rs (multiple of 32)
ap.add_argument("--passes", default="R,Rs,Rr")
ap.add_argument(
    "--sdpa_chunk", type=int, default=64
)  # the shipped launch: QWEN4_PF_SDPA_CHUNK=64, QWEN4_PF_MASK_CHUNKS=64,64
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--layer", type=int, default=3)
ap.add_argument(
    "--hold_ack", default=""
)  # the window's timing handshake: before the timed pass Rr write the event timing_wait and wait for this file (the window's quiet hold is up); "" = no window, no wait
ap.add_argument(
    "--hold_wait", type=int, default=1500
)  # seconds to wait for the ack (then the pass runs unheld: the evaluator invalidates its timing)
a = ap.parse_args()
assert a.out.endswith(".jsonl") and not os.path.exists(
    a.out
), f"{a.out} exists: events append, a reused output would mix two runs"
assert a.users >= 2, "--users: the pool slots of the chain (both live users need a slot)"
torch.set_num_threads(1)
slots = [int(s) for s in a.slots.split(",")] if a.slots else tw.slots_of(a.users)
assert len(slots) == 2 and slots[0] != slots[1] and max(slots) < a.users, slots
plans = ts.tier_plans(a.tier)
live, total, cap = len(plans), sum(plans[0]), ts.slot_cap(a.tier)
assert all(sum(p) == total for p in plans) and total == a.tier - 1
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))  # noqa: E731
DIG = a.out[: -len(".jsonl")] + ".dig.npz"

w, cfg = qd.load_weights(a.layer)
geom = cfg.per_chip(4).qsa
ws = w.chip_shard(geom, 0)
H, ROW0 = ws.dims.hidden_size, 0
cos, sin = qd.rope_table_cfg(ws.dims, cap + 8)
tg = time.time()
BASE = a.out[: -len(".jsonl")]
XF = tw.RowFile(
    BASE + ".x.bin", H
)  # ONE bf16 stream [total, H]: both users get it, only their chunk boundaries differ; on disk (the window deletes it), read per chunk
X = tw.ar1_stream(total, H, a.seed)
for i in range(0, total, 65536):
    XF.append(X[i : i + 65536])
del X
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
        driver="w4v1",
        tier=a.tier,
        plans=plans,
        total=total,
        cap=cap,
        ksplit=a.ksplit,
        users=a.users,
        slots=slots,
        max_flat_row=slots[1] * cap + total - 1,  # the highest flat pool row the cell writes
        sub=a.sub,
        passes=a.passes,
        sdpa_chunk=a.sdpa_chunk,
        layer=a.layer,
        block_rows=shape.block_rows,
        sample=tw.SAMPLE,
        stream_secs=round(time.time() - tg, 1),
        host_peak_bytes=tw.host_peak_bytes(),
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


def run_pass(name, ref_out, ref_rec):
    """One pass on a fresh chain.  R (``ref_out`` None) writes the bf16 outputs to disk and keeps the output-row hashes and runs the CPU reference on every row; the others compare to R's outputs (read back from disk) chunk by chunk (``OutAcc``), keep nothing, and run the reference on the rows whose token set differs from R's (``ref_rec``)."""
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
    rc = tw.Recorder(live, total, cap, slots)
    outs = ohash = None
    acc = tw.OutAcc() if ref_out is not None else None
    nan = False
    try:
        for ui, plan in enumerate(plans):
            u = slots[ui]  # the pool slot of this user
            p0 = 0
            pre.tap = ("rows",)
            for t_ in plan:
                xd = pre.upload(XF.read(p0, t_), p0)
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
                o = ttnn.to_torch(od)[0, 0, :t_]
                assert o.dtype == torch.bfloat16, f"layer output dtype {o.dtype}: the host budget assumes bf16"
                nan = nan or bool(torch.isnan(o).any())
                if ref_out is None:
                    if outs is None:
                        outs = [tw.RowFile(f"{BASE}.rout{u}.bin", H) for u in range(live)]
                        ohash = torch.zeros(live, total, dtype=torch.int64)
                    outs[ui].append(o)
                    ohash[ui, p0 : p0 + t_] = tw.out_hash(o)
                else:
                    acc.add(o, ref_out[ui].read(p0, t_), p0)
                rc.add(
                    ui, p0, t_, pre.dbg.pop("rows", []), ref=ref_out is None, vs=ref_rec
                )  # the real rows that ran the sparse regime
                pre.dbg.clear()
                rec(dict(event="chunk", pass_=name, user=ui, p0=p0, t=t_, secs=round(secs, 4)))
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
            t=round(time.time(), 2),
            nan=nan,
            peak_delta_bytes_per_bank=mem.peak,
            marks={k: v for k, v in sorted(mem.at.items())},
            program_cache_entries=progs,
            host_peak_bytes=tw.host_peak_bytes(),
            rows=True,
            sub=sub,
        )
    )
    pre.close()
    chain.close()
    for ui, plan in enumerate(plans):
        rec(dict(event="sel_check", pass_=name, **rc.check(plan, ui)))
    if ref_out is None:
        np.savez(DIG, dig=rc.dig, have=rc.have, ohash=ohash.numpy())
    return outs, rc, acc


res = {}
for name in a.passes.split(","):
    if (
        name == "Rr" and a.hold_ack
    ):  # the timed pass: the window brings up its quiet hold first (one hold <= 15 min, only for this pass)
        rec(dict(event="timing_wait", t=round(time.time(), 2), load1=float(open("/proc/loadavg").read().split()[0])))
        ack = tw.wait_ack(a.hold_ack, a.hold_wait)
        rec(
            dict(
                event="timing_go",
                t=round(time.time(), 2),
                ack=ack,
                load1=float(open("/proc/loadavg").read().split()[0]),
            )
        )
    outs, rc, acc = run_pass(name, res["R"][0] if "R" in res else None, res["R"][1] if "R" in res else None)
    if name == "R":
        res["R"] = (outs, rc)
        continue
    if "R" not in res:
        continue
    tag = f"{name}_vs_R"  # compared right away: only R is kept
    rec(dict(event="compare", tag=tag, **acc.result()))
    for ui, plan in enumerate(plans):
        rec(dict(event="sel_cmp", tag=tag, user=ui, **tw.compare_recorders(plan, ui, res["R"][1], plan, ui, rc)))
if "R" in res:  # the same tokens through different chunk boundaries (user 0 vs user 1)
    outs, rc = res["R"]
    acc = tw.OutAcc()
    for i in range(0, total, 8192):
        n_ = min(8192, total - i)
        acc.add(outs[0].read(i, n_), outs[1].read(i, n_), i)
    rec(dict(event="compare", tag="U1_vs_U0", **acc.result()))
    rec(dict(event="sel_cmp", tag="U1_vs_U0", user=1, **tw.compare_recorders(plans[0], 0, rc, plans[1], 1, rc)))
rec(dict(event="done", passes=a.passes.split(","), host_peak_bytes=tw.host_peak_bytes()))
for f in [XF] + (res["R"][0] if "R" in res else []):
    f.remove()
ttnn.close_mesh_device(dev)

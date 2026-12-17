# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""R0 (DRAFTER_LEVERS.md, D-749): the STAGE CALIBRATION cell of the mesh drafter. ONE process, NO model boot (drafter weights + the target's embed / head tables only, like ``draft_ge4.py``), the real 1 x 4 ring:

    bin/chips.sh run ke_cal -- python <this file> --label ke_cal [--fused v3,stage_pack,host_lean] [--merge dev]      (the caller holds the claim: ALL 4 chips)
    python <this file> --tiny --label tiny                   # plumbing check on the simulator (view ranks on one device, no trace sections)

Where do the 5.0 ms of D go? Measured separately (one JSON ``g0/ke_cal_<label>.json`` + one SUMMARY line; every number is a median of --reps repeats, ms unless ``_us``):
  host   : ``build_tables`` (full / lean), ``additive_mask`` (stock / fast), ``pack_round_host``, the torch -> host-tensor conversion of each staged table.
  writes : every ``stage_round`` table upload alone (``DraftFused._stage``: replicated to the 4 chips; device idle), the stock ``stage_round`` (10 writes) vs ``stage_round_packed`` (4 writes) vs the dev merge's ``set_anchors``,
           a write-size scan (2 KB .. 532 KB) = fixed cost + per-byte cost of ``copy_host_to_device_tensor``, the words readback after a sync.
  traces : trace A (append .. top-16 [+ device merge]) and trace B (codebook gathers, all-reduces, edge matmul, walk) replayed ALONE: back-to-back (device time) and one at a time (+ launch + sync); A + B back-to-back =
           the device floor of a round; the D of the ``step`` loop (host staging + A + B + words) next to it, so ``D - floor`` = the host / idle share; trace A with the HOST merge variant (same captured ops without the
           device merge) = what the merge ops cost inside the trace.
  micro  : device ms per call (a trace of repeated calls, slope between two repeat counts; launch overhead reported as the intercept) of: the 12 all-reduce shapes (block AR [1, 1, 32, hidden], codebook AR),
           ``unpack_round`` (R-T1), the merge ops one by one (pack, all_gather, topk k=64 (sort by id) + gather, tie / key2 chain, topk 16 + gathers, the tail), B's pieces (the codebook gathers, ``finish_proposals``).
Exit 0 iff the sections ran (a calibration: no gates)."""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
G0 = "/home/ttuser/ssinghal/qwen4_program/g0"

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--fused", default="v3,stage_pack,host_lean")
ap.add_argument("--merge", default="dev", choices=["host", "dev", "devk"])
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--bench", type=int, default=60, help="step() rounds of the D loop")
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--trace-mb", type=int, default=256)
ap.add_argument("--l1-small", type=int, default=4096)
ap.add_argument(
    "--tiny",
    action="store_true",
    help="plumbing check: synthetic fixture; view ranks on one device (simulator), no trace sections",
)
ap.add_argument(
    "--mock",
    action="store_true",
    help="MOCK 4xP150 cluster (nothing executes; a trace CAPTURE segfaults there, baseline too): no captures, the host API of every section runs eagerly (implies --tiny --spmd)",
)
ap.add_argument(
    "--spmd",
    action="store_true",
    help="with --tiny: the REAL arrangement (one SPMD rank on the 1 x 4 ring: silicon or the MOCK 4xP150 cluster: nothing executes there, the host API and the trace captures run)",
)
args = ap.parse_args()
if args.mock:
    args.tiny = args.spmd = True
B, K, TP = 4, args.k, 4
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, close_ring, open_dev, open_ring  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import FusedOpts, pack_round_host  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import TraceStage, build_mesh_drafter  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, synth_draft  # noqa: E402

DRAM, TILE, RM, U32, BF16, FP32 = (
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.TILE_LAYOUT,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.uint32,
    ttnn.bfloat16,
    ttnn.float32,
)
med = lambda x: round(statistics.median(x), 4)  # noqa: E731
us = lambda x: round(statistics.median(x) * 1e6, 1)  # noqa: E731


def timeit(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return ts


if args.tiny:
    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
    _g = torch.Generator().manual_seed(11)
    emb = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
else:
    sys.path.insert(0, G0)
    import eval_al as E

    cfg = DraftConfig.from_json(f"{G0}/draft")
    emb, head = (t.clone() for t in E.load_target_tables())
    raw = load_raw(f"{G0}/draft")
spmd = not args.tiny or args.spmd
traced = spmd and not args.mock  # (trace sections: captures)
mesh = open_dev() if args.tiny and not args.spmd else open_ring(args.trace_mb, args.l1_small)
say("device open", mesh)
emb_t = ttnn.from_torch(emb.to(torch.bfloat16), dtype=BF16, layout=RM, device=mesh, memory_config=DRAM)
opts = FusedOpts.from_spec(args.fused)
dr = build_mesh_drafter(
    mesh,
    raw,
    cfg,
    emb_t,
    head,
    tp=TP,
    B=B,
    opts=opts,
    spmd=spmd,
    trace=spmd,
    warm=10**6 if args.mock else args.warm,
    ks=(K,),
    merge=args.merge,
)
dr.profile = True
r0 = dr.ranks[0]
pl = r0.place
say(f"drafter up: spmd={spmd} merge={args.merge} opts={r0.o}")
out = dict(label=args.label, fused=args.fused, merge=args.merge, spmd=spmd, reps=args.reps)
sync = lambda: ttnn.synchronize_device(mesh)  # noqa: E731

# ------------------------------------------------------------------------------------------------------------------------------------ persistent inputs of the micro sections (allocated BEFORE any capture)
nk = B * K
qh, hd, hid = r0.s.q_heads, cfg.hd, cfg.hidden
zt = lambda *shape, dt=BF16, lay=TILE: pl.put(
    torch.zeros(*shape).to(torch.bfloat16 if dt == BF16 else torch.float32), dt, lay
)  # noqa: E731
ar_blk = zt(1, 1, B * LANE_ROWS, hid)
ar_cb = zt(1, nk, cfg.topk, cfg.rank)
sc_scratch = {}  # write-size scan targets
SCAN = [(32, 32), (32, 128), (128, 128), (128, 512), (128, 2080)]
for rows, cols in SCAN:
    sc_scratch[(rows, cols)] = zt(1, 1, rows, cols)
v16 = zt(1, 1, nk, cfg.topk)
ix16 = pl.put(torch.zeros(1, 1, nk, cfg.topk, dtype=torch.int32), ttnn.uint16, TILE)
pk_in = zt(1, 1, nk, 2 * cfg.topk, dt=FP32, lay=RM)
g_in = zt(1, 1, nk, TP * 2 * cfg.topk, dt=FP32, lay=RM)
if (
    dr.mk
):  # R1: the merge kernel's time depends on its data: a realistic gathered payload (per chip: 16 sorted-desc normal values as fp32 bits | 16 random local ids as raw uint32 words) instead of zeros
    _rng = np.random.default_rng(1)
    _w = np.zeros((nk, TP, 2 * cfg.topk), np.uint32)
    _v = np.sort(_rng.standard_normal((nk, TP, cfg.topk)).astype(np.float32), -1)[:, :, ::-1]
    _w[:, :, : cfg.topk] = np.ascontiguousarray(_v).view(np.uint32) & np.uint32(
        0xFFFF0000
    )  # bf16-exact, sorted descending
    _w[:, :, cfg.topk :] = _rng.integers(0, cfg.vocab // TP, size=(nk, TP, cfg.topk)).astype(np.uint32)
    g_in = pl.put(
        torch.from_numpy(np.ascontiguousarray(_w.reshape(1, 1, nk, TP * 2 * cfg.topk).view(np.float32))), FP32, RM
    )
vals_in = zt(1, 1, nk, TP * cfg.topk, dt=FP32)
gid_in = zt(1, 1, nk, TP * cfg.topk, dt=FP32)
key_in = zt(1, 1, nk, TP * cfg.topk, dt=FP32)
dm = dr.dm.get(K, [None])[0]
if dm is not None and not dr.mk:  # the index tensors of the two top-ks (their real dtypes), kept for the gather micros
    _k1, p1_in = ttnn.topk(ttnn.rsub(gid_in, dm.gid_top), k=TP * cfg.topk, dim=-1, largest=True, sorted=True)
    _k2, pos_in = ttnn.topk(key_in, k=cfg.topk, dim=-1, largest=True, sorted=True)
taps_slots = [
    zt(1, 1, B * LANE_ROWS, hid) for _ in range(cfg.ntaps)
]  # the K-G tap slots (persistent, rewritten in place)
say("micro inputs allocated")

# ------------------------------------------------------------------------------------------------------------------------------------ S1 host
p_ctx, p_blk = np.array([2048, 2100, 2200, 2300]), np.array([2052, 2104, 2205, 2306])
lo = np.zeros(B, np.int64)
host = {}
for lean in (False, True):
    host[f"build_tables_{'lean' if lean else 'full'}_us"] = us(
        timeit(lambda: build_tables(cfg, B, p_ctx, p_blk, qh, lo=lo, lean=lean), 40)
    )
host["additive_mask_us"] = us(
    timeit(
        lambda: R.additive_mask(
            list(p_blk), LANE_ROWS, cfg.ring_slots, cfg.window, heads=qh, dtype=torch.bfloat16, lo=lo
        ),
        40,
    )
)
host["additive_mask_fast_us"] = us(
    timeit(
        lambda: R.additive_mask_fast(
            list(p_blk), LANE_ROWS, cfg.ring_slots, cfg.window, heads=qh, dtype=torch.bfloat16, lo=lo
        ),
        40,
    )
)
T = build_tables(cfg, B, p_ctx, p_blk, qh, lo=lo, lean=True)
ids = torch.randint(0, 900, (B, LANE_ROWS)).reshape(-1)
qs = hd**-0.5 if r0.o.attn_mm else 1.0
host["pack_round_host_us"] = us(timeit(lambda: pack_round_host(T, ids, B, qh, hd, qs), 40))
host["from_torch_ctx_cos_us"] = us(
    timeit(lambda: ttnn.from_torch(T.ctx_cos.reshape(1, 1, B * LANE_ROWS, hd), dtype=BF16, layout=TILE), 20)
)
host["from_torch_mask_us"] = us(
    timeit(lambda: ttnn.from_torch(T.mask.reshape(B, 1, qh * LANE_ROWS, cfg.ring_slots), dtype=BF16, layout=TILE), 20)
)
out["host"] = host
say("S1 host", host)

# ------------------------------------------------------------------------------------------------------------------------------------ S2 writes (device idle: a sync before every timed call)
W = {}
tabs = dict(ctx_cos=T.ctx_cos, ctx_sin=T.ctx_sin, cosk=T.blk_cos, sink=T.blk_sin, mask=T.mask, ids=ids)
for name, x in tabs.items():
    t = r0.P[name]
    W[f"stage_{name}_us"] = us(timeit(lambda: (sync(), r0._stage(name, x)), args.reps))
    W[f"stage_{name}_bytes"] = int(np.prod(t.shape)) * (4 if name == "ids" else 2)
W["set_pos_us"] = us(timeit(lambda: (sync(), r0.set_pos(r0.pos_ctx, p_ctx)), args.reps))
W["stage_round_us"] = us(timeit(lambda: (sync(), r0.stage_round(T, ids)), args.reps))
if r0.PK is not None:
    W["stage_round_packed_us"] = us(timeit(lambda: (sync(), r0.stage_round_packed(T, ids)), args.reps))
    a_, q_, i_ = pack_round_host(T, ids, B, qh, hd, qs)
    W["pk_a_us"] = us(timeit(lambda: (sync(), r0._refill(r0.PK["a"], a_)), args.reps))
    W["pk_q_us"] = us(timeit(lambda: (sync(), r0._refill(r0.PK["q"], q_)), args.reps))
    W["pk_i_us"] = us(timeit(lambda: (sync(), pl.refill(r0.PK["i"], i_, U32, RM)), args.reps))
if dm is not None:
    W["merge_set_anchors_us"] = us(
        timeit(lambda: (sync(), [d.set_anchors(np.full(B, 5)) for d in dr.dm[K]]), args.reps)
    )
scan = {}
for (rows, cols), t in sc_scratch.items():
    x = torch.randn(1, 1, rows, cols).to(torch.bfloat16)
    h = ttnn.from_torch(x, dtype=BF16, layout=TILE)
    scan[f"{rows}x{cols}_{rows * cols * 2}B_us"] = us(
        timeit(lambda: (sync(), ttnn.copy_host_to_device_tensor(h, t)), args.reps)
    )
W["write_size_scan"] = scan
out["writes"] = W
say("S2 writes", {k: v for k, v in W.items() if k != "write_size_scan"})
say("write size scan", scan)

# ------------------------------------------------------------------------------------------------------------------------------------ S3 round loop (captures A and B) + traces alone
slots = taps_slots
rng = torch.Generator().manual_seed(11)
rows = (torch.randn(cfg.ntaps, B * LANE_ROWS, hid, generator=rng) * 0.7).to(torch.bfloat16)
for j, s in enumerate(slots):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(rows[j].reshape(1, 1, B * LANE_ROWS, hid).contiguous(), dtype=BF16, layout=TILE), s
    )
dr.dlen[:] = 2048
dr.lo[:] = 0
p = [2048] * B
words_us = []


def step(taps, i):
    global p
    rin = RoundIn(np.array(p), np.ones(B, np.int64), np.full(B, 5, np.int64) + i % 7, np.ones(B, bool))
    t = time.perf_counter()
    o = dr.step(taps, rin, K)
    t1 = time.perf_counter()
    o.read()
    t2 = time.perf_counter()
    dr.prof[-1]["words_ms"] = (t2 - t1) * 1e3
    p = [x + 1 for x in p]
    return (t2 - t) * 1e3, (t1 - t) * 1e3


dr.step(
    None, RoundIn(np.array(p), np.ones(B, np.int64), np.full(B, 5, np.int64), np.ones(B, bool)), K
).read()  # the first draft (no taps)
for i in range(args.warm + 3):
    step(slots, i)
d_ms, enq_ms = zip(*[step(slots, i) for i in range(args.bench)])
prof = dr.prof[-args.bench :]
T3 = dict(
    d_ms=med(d_ms),
    enqueue_ms=med(enq_ms),
    host_split={k: med([r[k] for r in prof]) for k in ("a_ms", "merge_ms", "b_ms", "words_ms")},
    trace_errors=dr.trace_errors,
)
say("S3 loop", T3)
a, b = (dr._a.get((K, False)), dr._b.get(K)) if traced else (None, None)
if a is not None and b is not None and a.tid is not None and b.tid is not None:

    def alone(stage, nrep):
        sync()
        t = time.perf_counter()
        for _ in range(nrep):
            ttnn.execute_trace(mesh, stage.tid, cq_id=0, blocking=False)
        sync()
        pip = (time.perf_counter() - t) / nrep * 1e3
        one = []
        for _ in range(nrep):
            sync()
            t = time.perf_counter()
            ttnn.execute_trace(mesh, stage.tid, cq_id=0, blocking=False)
            sync()
            one.append((time.perf_counter() - t) * 1e3)
        return round(pip, 4), med(one)

    r0.stage_round_packed(T, ids) if r0.PK is not None else r0.stage_round(T, ids)
    T3["A_alone_pipelined_ms"], T3["A_alone_single_ms"] = alone(a, args.reps)
    T3["B_alone_pipelined_ms"], T3["B_alone_single_ms"] = alone(b, args.reps)
    sync()
    t = time.perf_counter()
    for _ in range(args.reps):
        ttnn.execute_trace(mesh, a.tid, cq_id=0, blocking=False)
        ttnn.execute_trace(mesh, b.tid, cq_id=0, blocking=False)
    sync()
    T3["A_plus_B_pipelined_ms"] = round(
        (time.perf_counter() - t) / args.reps * 1e3, 4
    )  # the device floor of a round (no host work between the two)
    T3["D_minus_floor_ms"] = round(T3["d_ms"] - T3["A_plus_B_pipelined_ms"], 4)
    # trace A of the HOST merge variant: the same ops without the device merge (persistent top-16 copies instead)
    if args.merge in ("dev", "devk"):

        def stage_a_host(t_, k_):
            dr.merge = "host"
            try:
                return dr._stage_a(t_, k_)
            finally:
                dr.merge = "dev"

        ah = TraceStage(mesh, stage_a_host, trace=True, warm=0)
        ah(slots, K)
        if ah.tid is not None:
            T3["A_hostvariant_pipelined_ms"], T3["A_hostvariant_single_ms"] = alone(ah, args.reps)
            T3["merge_in_trace_ms"] = round(T3["A_alone_pipelined_ms"] - T3["A_hostvariant_pipelined_ms"], 4)
            ah.release()
        else:
            T3["A_hostvariant_error"] = ah.error
    words = dr.words[K]
    sync()
    T3["words_read_us"] = us(timeit(lambda: pl.read(words), args.reps))
out["round"] = T3
say("S3 traces", T3)

# ------------------------------------------------------------------------------------------------------------------------------------ S4 micro: device ms per call
M = {}


def micro(name, fn, reps=(4, 12), runs=6):
    """device ms of one ``fn()`` (it frees its outputs): a trace of r back-to-back calls for two r; slope = ms per call, intercept = launch + sync overhead."""
    if not traced:
        M[name] = None
        return
    try:
        fn()
        sync()
        pts = []
        for r in reps:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                for _ in range(r):
                    fn()
            finally:  # (a device left capturing records, not runs, every later op)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ts = []
            for _ in range(runs):
                sync()
                t = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                sync()
                ts.append((time.perf_counter() - t) * 1e3)
            ttnn.release_trace(mesh, tid)
            pts.append(med(ts))
        slope = (pts[1] - pts[0]) / (reps[1] - reps[0])
        M[name] = dict(ms=round(slope, 4), overhead_ms=round(pts[0] - slope * reps[0], 4))
    except Exception as e:  # noqa: BLE001
        M[name] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"
    say("micro", name, M[name])


free = lambda *ts: [ttnn.deallocate(t) for t in ts]  # noqa: E731
micro("ar_block_[1,1,32,hidden]", lambda: free(dr.reduce([ar_blk])))
micro("ar_codebook_[1,n,16,rank]", lambda: free(dr.reduce([ar_cb])))
if r0.PK is not None:
    micro("unpack_round", lambda: r0.unpack_round())
if dm is not None:
    d0 = dr.dm[K][0]
    drop = (lambda *t: None) if dr.mk else free  # (the kernel pack returns its persistent buffer: never deallocated)
    micro("merge_pack", lambda: drop(d0.pack(v16, ix16)))
    micro("merge_all_gather", lambda: free(dr._gather([pk_in])))
    w = TP * cfg.topk
    stock = (
        not dr.mk
    )  # the stock-op chain's pieces (the kernel merge has none: pack, the all_gather and the merge kernel are its three programs)
    if stock:

        def sort_by_id():
            key, p1 = ttnn.topk(ttnn.rsub(gid_in, d0.gid_top), k=w, dim=-1, largest=True, sorted=True)
            free(key, p1)

        def tie_chain():
            tie = ttnn.where(ttnn.lt(vals_in, 0.0), d0.iota, ttnn.rsub(d0.iota, float(w - 1)))
            key2 = ttnn.bitcast(ttnn.bitwise_or(ttnn.bitcast(vals_in, U32), ttnn.typecast(tie, U32)), FP32)
            free(tie, key2)

        micro("merge_topk_k64_sort_by_id", sort_by_id)
        micro("merge_gather_vals_by_p1", lambda: free(ttnn.gather(vals_in, -1, index=p1_in)))
        micro("merge_tie_key2_chain", tie_chain)
        micro("merge_topk16_by_key", lambda: free(*ttnn.topk(key_in, k=cfg.topk, dim=-1, largest=True, sorted=True)))
        micro("merge_gather_top16", lambda: free(ttnn.gather(vals_in, -1, index=pos_in)))
    micro("merge_finish_whole", lambda: d0.finish(g_in))
    micro("merge_whole_pack_gather_finish", lambda: d0.finish(dr._gather([d0.pack(v16, ix16)])))
    if traced:
        out["merge_ops_sum_ms"] = round(
            sum(
                v["ms"]
                for k_, v in M.items()
                if k_.startswith("merge_")
                and isinstance(v, dict)
                and k_ != "merge_whole_pack_gather_finish"
                and (
                    dr.mk or k_ != "merge_finish_whole"
                )  # (stock: the pieces; kernel: pack + all_gather + the merge kernel)
            ),
            4,
        )
rk = dr.ranks[0]
pcs = lambda: free(dr.reduce([rk._gather(rk.pred_cb, dr.pidx[K][0])]))  # noqa: E731
micro("b_codebook_gather_plus_ar", pcs)
micro(
    "b_finish_proposals",
    lambda: rk.finish_proposals(
        dr.rows[K], dr.vals[K], dr.cand[K], None, K, pc_sc=(ar_cb, ar_cb), read=False, out=dr.words.get(K)
    ),
)
out["micro"] = M
out["seconds"] = round(time.time() - t0)
for stage in list(dr._a.values()) + list(dr._b.values()):
    stage.release()
(close_dev if args.tiny and not args.spmd else close_ring)(mesh)
json.dump(
    out,
    open(
        f"{os.environ.get('CLAUDE_JOB_DIR', '/tmp')}/tmp/ke_cal_tiny.json"
        if args.tiny
        else f"{G0}/ke_cal_{args.label}.json",
        "w",
    ),
    indent=1,
)
print(
    f"SUMMARY ke_cal {args.label} fused={args.fused} merge={args.merge} spmd={int(spmd)} D={T3['d_ms']} host_split={T3['host_split']} "
    f"A_alone={T3.get('A_alone_pipelined_ms')} B_alone={T3.get('B_alone_pipelined_ms')} floor={T3.get('A_plus_B_pipelined_ms')} merge_in_trace={T3.get('merge_in_trace_ms')} "
    f"stage_round_us={W['stage_round_us']} packed_us={W.get('stage_round_packed_us')} build_tables_full_us={host['build_tables_full_us']} lean_us={host['build_tables_lean_us']} trace_errors={T3['trace_errors']} DONE"
)
sys.exit(0)

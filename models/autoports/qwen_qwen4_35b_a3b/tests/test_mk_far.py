# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fabric all-reduce as a builder stage: matvec (1024 x 2048 per chip, different weights per chip) -> all-reduce
-> consumer core, in ONE program per chip (MkBuilder), vs torch.

Exactness: a second program runs the same matvec to DRAM (the device's own bf16 partials p_c); the all-reduce result
must equal bf16_rne((p0 + p1) + (p2 + p3)) (fp32 sums) bit for bit, on every chip. Then repeated launches with new x
(interleaved with the reference program), trace replays (counters), and per-core timestamps: matvec end -> consumer.

Run (device jobs only through tools/devjob.sh):
  tools/devjob.sh far_mk 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_far.py --bs 1,32
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder, tiny_rows_for
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import ArOut, FabricAllReduceStage, FarMatvec, FarSink
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

PRODUCER = (4, 4)
SINK = (6, 4)
K, N = 1024, 2048


def x_host(x: torch.Tensor, tr: int):
    xp = torch.zeros(1, 1, tr, x.shape[1])
    xp[0, 0, : x.shape[0]] = x
    return xp


def x_tensor(mesh, x, tr):
    return ttnn.from_torch(x_host(x, tr), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([tr, TILE]),
                           device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def set_x(mesh, xt, x, tr):
    h = ttnn.from_torch(x_host(x, tr), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([tr, TILE]),
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    ttnn.copy_host_to_device_tensor(h, xt)


def build(mesh, B, ws, xt, *, sched, probe, tiny=False):
    """(reference program: matvec -> DRAM, all-reduce program, ar, mv, sink, result buffer)"""
    ref = MkBuilder(mesh, batch=B, tiny=tiny)
    xf = ref.add(XFeed("x", PRODUCER, K, x_dram=xt))
    mv_ref = ref.add(Matvec("mv", ws, xf, out_dtype="bf16"))
    prog_ref = ref.build()

    b = MkBuilder(mesh, batch=B, probe=probe, tiny=tiny)
    xf = b.add(XFeed("x", PRODUCER, K, x_dram=xt))
    v = 2048 if B > 16 else 64 * B
    res = b.l1_sharded([SINK], [1, 64 * v // 4], "u32")
    ar = FabricAllReduceStage("ar", ArOut([SINK], res, sem_key="res"), sched=sched)
    mv = b.add(FarMatvec("mv", ws, xf, ar))
    b.add(ar)
    sink = b.add(FarSink("sink", ar, SINK))
    prog = b.build()
    return prog_ref, mv_ref, prog, ar, mv, sink, res


def results(ar, res, B):
    return [ar.unpack(ttnn.to_torch(t).reshape(-1), B) for t in ttnn.get_device_tensors(res)]


def check(tag, outs, parts):
    p = [t.float() for t in parts]
    s = (p[0] + p[1]) + (p[2] + p[3])
    exact = s.bfloat16().float()
    same = all(torch.equal(outs[0], o) for o in outs[1:])
    mism = int((outs[0] != exact).sum())
    full = torch.stack(p).sum(0)
    err = (outs[0] - full).abs().max().item() / (full.abs().max().item() + 1e-9)
    ok = same and mism == 0
    print(f"  {tag}: chips bitwise identical={same} mismatches vs bf16_rne(fp32 sum of the device partials) "
          f"{mism}/{exact.numel()} (rel err vs fp32 sum {err:.2e}) -> {'PASS' if ok else 'FAIL'}", flush=True)  # fmt: skip
    return ok


def lane_words(ar):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.fabric_ar import read_words
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import MK_SYNC_WORDS

    return read_words(ar.sync, MK_SYNC_WORDS)


def timing(prog, ar, mv, sink, b_readers, mhz):
    """per chip (us): matvec end (last reader) -> lane send done / reduce done / result pushed / consumer saw it"""
    m = prog.marks()
    out = {}
    for chip, rows in m.items():
        t_mv = max(int(rows[c][32 + mv.index]) for c in b_readers)
        lanes = [rows[l] for l in ar.lanes]
        d = (
            lambda t: ((t - t_mv) & 0xFFFFFFFF) / mhz
            if ((t - t_mv) & 0xFFFFFFFF) < 1 << 31
            else -(((t_mv - t) & 0xFFFFFFFF) / mhz)
        )  # noqa: E731,E501
        W = {
            "own": (128, 110),
            "r1sent": (128, 111),
            "red_br": (128, 112),
            "r2sent": (128, 113),
            "ownpush": (256, 114),
            "r1in": (256, 115),
            "red": (256, 116),
            "r2in": (256, 117),
            "dlv": (256, 118),
            "sig": (256, 119),
        }
        print(f"    chip {chip} lane phases (us after the last reader's matvec end, max over lanes): " + " ".join(
            f"{k} {max(d(int(r[o + i])) for r in lanes):.2f}" for k, (o, i) in W.items()), flush=True)  # fmt: skip
        out[chip] = dict(
            send=max(d(int(r[ar.index])) for r in lanes),
            reduce=max(d(int(r[64 + ar.index])) for r in lanes),
            pushed=max(d(int(r[32 + ar.index])) for r in lanes),
            sink=d(int(rows[SINK][32 + sink.index])),
        )
    return out


def run_b(mesh, B, args):
    torch.manual_seed(B)
    ws = [torch.randn(K, N) / K**0.5 for _ in range(4)]
    tr = tiny_rows_for(B) if args.tiny else (16 if B <= 16 else 32)
    x = torch.randn(B, K).bfloat16().float()
    xt = x_tensor(mesh, x, tr)
    prog_ref, mv_ref, prog, ar, mv, sink, res = build(mesh, B, ws, xt, sched=args.sched, probe=True, tiny=args.tiny)
    print(f"B={B}: schedule {['mcast', 'rs'][ar.sched]} lanes {ar.lanes} QP={ar.geom.qp} PT={ar.geom.pt} "
          f"V={ar.geom.v} nbuf={ar.nbuf}", flush=True)  # fmt: skip
    ok = True
    n_ar = 0
    # launches with new x, interleaved with the reference program
    for i in range(args.launches):
        if i:
            x = torch.randn(B, K).bfloat16().float()
            set_x(mesh, xt, x, tr)
        prog_ref.run()
        parts = [mv_ref.result(c, B) for c in range(4)]
        prog.run()
        n_ar += 1
        ttnn.synchronize_device(mesh)
        ok &= check(f"launch {i}", results(ar, res, B), parts)
    # back-to-back launches, no sync
    for _ in range(args.b2b):
        prog.run()
        n_ar += 1
    ttnn.synchronize_device(mesh)
    ok &= check(f"{args.b2b} back-to-back launches", results(ar, res, B), parts)
    # trace replays
    if args.replays:
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(args.per_trace):
                prog.run()
        finally:
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        n_ar += args.replays * args.per_trace
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        ok &= check(f"{args.replays} trace replays x {args.per_trace}", results(ar, res, B), parts)
    w = lane_words(ar)
    gens = sorted({int(t[l, k]) for t in w for l in range(ar.L) for k in (7, 8, 9)})
    cnt_ok = gens == [n_ar + args.gen0]
    print(f"  persistent counters {gens} expected [{n_ar + args.gen0}] -> {'PASS' if cnt_ok else 'FAIL'}", flush=True)
    ok &= cnt_ok
    args.gen0 += n_ar
    # timing (single launches, per-core timestamps)
    ph = {c: {k: [] for k in ("send", "reduce", "pushed", "sink")} for c in range(4)}
    for _ in range(args.time_launches):
        prog.run()
        ttnn.synchronize_device(mesh)
        t = timing(prog, ar, mv, sink, prog.b.readers.cores, args.mhz)
        for c in t:
            for k, v in t[c].items():
                ph[c][k].append(v)
    args.gen0 += args.time_launches
    med = {c: {k: statistics.median(v) for k, v in ph[c].items()} for c in ph}
    for c in range(4):
        print(f"  chip {c}: matvec end -> " + ", ".join(f"{k} {v:.2f}" for k, v in med[c].items()) + " us (median of "
              f"{args.time_launches})", flush=True)  # fmt: skip
    crit = min(med[c]["sink"] for c in range(4))
    print(f"B={B}: {'PASS' if ok else 'FAIL'}  matvec end -> consumer: {crit:.2f} us (the chip whose matvec finished "
          f"last), {max(med[c]['sink'] for c in range(4)):.2f} us max over chips", flush=True)  # fmt: skip
    return ok, dict(sched=ar.sched, crit_us=crit, phases=med, pass_=ok)


def soak(mesh, B, args):
    """--soak N: N all-reduce iterations back to back (trace replays of --soak-per-trace launches, no sync between),
    to look for a counter / fabric wrap (e.g. 2^23 iterations: the served decode hang after ~102.3K steps x 82
    all-reduces). Every --soak-every iterations: sync, the result vs the reference partials (x unchanged: the same sum
    every launch) and the persistent GEN words vs the iteration count; a stall shows as the last progress line."""
    import time

    torch.manual_seed(B)
    ws = [torch.randn(K, N) / K**0.5 for _ in range(4)]
    tr = tiny_rows_for(B) if args.tiny else (16 if B <= 16 else 32)
    x = torch.randn(B, K).bfloat16().float()
    xt = x_tensor(mesh, x, tr)
    prog_ref, mv_ref, prog, ar, mv, sink, res = build(mesh, B, ws, xt, sched=args.sched, probe=False, tiny=args.tiny)
    prog_ref.run()
    parts = [mv_ref.result(c, B) for c in range(4)]
    prog.run()
    ttnn.synchronize_device(mesh)
    ok = check("soak: first launch", results(ar, res, B), parts)
    n = 1
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(args.soak_per_trace):
            prog.run()
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    every = max(args.soak_every // args.soak_per_trace, 1) * args.soak_per_trace
    print(f"[soak] B={B}: {args.soak} iterations, {args.soak_per_trace} per replay, check every {every}", flush=True)
    t0 = time.time()
    while n < args.soak:
        for _ in range(every // args.soak_per_trace):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        n += every
        ttnn.synchronize_device(mesh)
        good = check(f"soak at {n}", results(ar, res, B), parts)
        w = lane_words(ar)
        gens = sorted({int(t[l, k]) for t in w for l in range(ar.L) for k in (7, 8, 9)})
        exp = (n + args.gen0) & 0xFFFFFFFF
        good &= gens == [exp]
        ok &= good
        print(f"[soak] {n} iterations ({n / 2**23:.3f} x 2^23), {time.time() - t0:.1f} s, "
              f"{(time.time() - t0) / n * 1e6:.2f} us/iteration, GEN {gens} expected [{exp}]"
              f"{'' if good else '  BAD'}", flush=True)  # fmt: skip
    ttnn.release_trace(mesh, tid)
    args.gen0 += n
    print(f"[soak] B={B}: {'PASS' if ok else 'FAIL'} after {n} all-reduce iterations", flush=True)
    return ok, dict(soak=n, pass_=ok)


def chain(mesh, B, R, use_ar, sched, launches, mhz):
    """R x (matvec 2048x2048 bf4 -> [all-reduce | local hand-off] -> x broadcast of the result) in one program; the
    steady-state period per link of the chain, from the readers' matvec-end marks (one chip clock: no cross-chip
    alignment needed; every all-reduce synchronises the chips)"""
    torch.manual_seed(7)
    b = MkBuilder(mesh, batch=B, probe=True)
    tr = b.tr
    x = torch.randn(B, 2048).bfloat16().float()
    xf = b.add(XFeed("x0", PRODUCER, 2048, x_dram=x_tensor(mesh, x, tr)))
    buf = b.l1_sharded([PRODUCER], [tr, 2048], "bf16", tile_rows=tr)
    mvs, ars, xfs = [], [], []
    for i in range(R):
        ws = [torch.randn(2048, 2048) / 2048**0.5 for _ in range(4)]
        if use_ar:
            ar = FabricAllReduceStage(f"ar{i}", ArOut([PRODUCER], buf, sem_key="xin"), sched=sched)
            mv = b.add(FarMatvec(f"mv{i}", ws, xf, ar, wdtype="bf4"))
            b.add(ar)
            ars.append(ar)
            tgt = ar.out.targets[PRODUCER]
        else:
            out = OutL1([PRODUCER], buf, "xin")
            mv = b.add(Matvec(f"mv{i}", ws, xf, wdtype="bf4", out=out))
            tgt = out.targets[PRODUCER]
        mvs.append(mv)
        if i < R - 1:
            xf = b.add(XFeed(f"x{i + 1}", PRODUCER, 2048, buf=buf, in_key="xin", in_target=tgt))
            xfs.append(xf)
    prog = b.build()
    print(f"chain B={B} R={R} ar={use_ar}: built", flush=True)
    per = []
    for _ in range(launches):
        prog.run()
        ttnn.synchronize_device(mesh)
        m = prog.marks()
        chips = []
        for chip, rows in m.items():
            ends = [max(int(rows[c][32 + mv.index]) for c in b.readers.cores) for mv in mvs]
            chips.append(((ends[-1] - ends[1]) & 0xFFFFFFFF) / mhz / (R - 2))
        per.append(max(chips))
    same = None
    if use_ar:
        outs = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(buf)]
        same = all(torch.equal(outs[0], o) for o in outs[1:])
    r = statistics.median(per), same
    del prog, b, buf
    gc.collect()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", default="1,32")
    ap.add_argument("--sched", default="auto")
    ap.add_argument("--launches", type=int, default=4)
    ap.add_argument("--b2b", type=int, default=20)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--per-trace", type=int, default=4)
    ap.add_argument("--time-launches", type=int, default=20)
    ap.add_argument("--mhz", type=float, default=1350.0)
    ap.add_argument("--json", default="")
    ap.add_argument("--ar-first", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="tiny [TR, 32] activation tiles (TR = B rounded up to 2^k)")
    ap.add_argument("--chain", type=int, default=0, help="R > 2: chain timing (period with / without all-reduce)")
    ap.add_argument("--soak", type=int, default=0, help="N all-reduce iterations back to back (wrap / fabric soak)")
    ap.add_argument("--soak-every", type=int, default=500000)
    ap.add_argument("--soak-per-trace", type=int, default=500)
    ap.add_argument("--trace-mb", type=int, default=1)
    args = ap.parse_args()
    args.gen0 = 0
    mesh = open_mesh("torus", trace_region_size=args.trace_mb << 20)
    allok, out = True, {}
    try:
        for B in [int(v) for v in args.bs.split(",")]:
            if args.soak:
                ok, r = soak(mesh, B, args)
                allok &= ok
                out[B] = r
                continue
            if args.chain:
                if args.ar_first:
                    chain(mesh, B, args.chain, True, args.sched, 1, args.mhz)
                base, _ = chain(mesh, B, args.chain, False, args.sched, args.time_launches, args.mhz)
                with_ar, same = chain(mesh, B, args.chain, True, args.sched, args.time_launches, args.mhz)
                print(
                    f"CHAIN B={B}: period per link {with_ar:.2f} us with the all-reduce, {base:.2f} us with a local "
                    f"hand-off -> all-reduce adds {with_ar - base:.2f} us (chips identical: {same})",
                    flush=True,
                )
                out[B] = dict(chain_ar=with_ar, chain_base=base, ar_us=with_ar - base)
                allok &= bool(same)
                continue
            ok, r = run_b(mesh, B, args)
            gc.collect()
            allok &= ok
            out[B] = r
    finally:
        close_mesh(mesh)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    print("ALL PASS" if allok else "SOME FAIL", flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())

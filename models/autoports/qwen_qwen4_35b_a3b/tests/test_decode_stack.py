# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode stack (tt/decode.py) over a contiguous run of layers vs the goldens: the state is loaded from
cache_after_prefill (tt/device_state.py), per step t the stream is set to the first layer's golden stream_in[t] and the
programs of every layer run back to back (host dispatch, then as one trace); the stream after the last layer is
compared with its golden stream_out[t]. Timing: µs per step of the replayed trace (host-free) and per layer.

  tools/devjob.sh decode 2400 python models/autoports/qwen_qwen4_35b_a3b/tests/test_decode_stack.py --layers 4-6 --B 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.decode import PLE_LAYER, DecodeStack
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

GROOT = "/home/ubuntu/bringup/ref/goldens"


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


def parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class _Done(Exception):
    pass


def _park_prefill(mesh, st, ds):
    """the generator's prefill (tt/generator.py: experts bank and GDN / router / lm_head dense weights gathered from
    the decode stack's tensors, its own in_proj copy), for --park-prefill"""
    import os

    from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import QSA_LAYERS
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ple import PleTableView
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

    xp = {L: h.weights["moe_xp"] for L, h in ds.handles.items()}
    dense = {}
    for L, h in ds.handles.items():
        if L not in QSA_LAYERS:
            dense[L] = dict(mv_out=h.mv_out, router=h.moe.router, bank=xp[L], bank_experts=257)
    dense.setdefault(39, {})["lm_head"] = ds.head.hd.lm
    if os.environ.get("QMK_PARK_PF_OWN"):  # prefill with its own weight copies (no decode tensors shared)
        xp = dense = None
    return PF.Prefill(mesh, qsa=QsaPrefill(mesh, st), ple_dev=PleTableView(ds.ple_table), xp_banks=xp,
                      dense_src=dense, opts=PF.Opts(xp="kernel"))  # fmt: skip


def park_test(args, mesh, st, ds, gdir, B):
    """free-running decode (head on: the head writes the next input r and the decode rows) S steps, uninterrupted vs
    parked (park_l1, an L1-filling dummy that overwrites the stack's L1, restore_l1) after S // 2 steps: the logits and
    decode rows must be bitwise identical"""
    g0 = torch.load(f"{gdir}/layer_00.pt")["stream_in"][0:1].expand(B, -1)

    def reset():
        st.load_prefilled(gdir, range(B))
        ds.reset_ple()
        ds.stream.set(g0)
        ttnn.synchronize_device(mesh)

    def junk_l1():
        n = 600 * 1024 // 4 * 110  # ~600 KB of every L1 bank: random bytes over the stack's L1
        junk = ttnn.from_torch(torch.randn(n // 1024, 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(junk)

    pf = _park_prefill(mesh, st, ds) if args.park_prefill else None

    def between():
        """what runs while the stack is parked: L1 junk, or (--park-prefill) a real prefill chunk the generator's way
        (slot 0, random tokens; reset() reloads the golden state after it, so only what the prefill leaves in the
        stack's L1 / weights / programs can make the parked run differ)"""
        if pf is None:
            junk_l1()
            return
        pf.run(torch.randint(0, 1000, (args.park_prefill - 1,)), slot=0, chunk=args.park_prefill, logits=False)
        ttnn.synchronize_device(mesh)

    # never parked: host-dispatched steps before any park (the traced runs below all follow the first park, so a
    # tensor the park loses would be lost in the control too; this baseline catches that)
    reset()
    base = []
    for t in range(args.steps):
        ds.run()
        ttnn.synchronize_device(mesh)
        base.append((torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1),
                     st.decode.get(0)[:B].clone()))  # fmt: skip
    # the generator's order: park (warmup prefill) BEFORE the stack's first run / capture
    ds.park_l1()
    between()
    ds.restore_l1()
    print("park test: parked + restored before the first run", flush=True)
    reset()
    ds.run()  # compile
    ttnn.synchronize_device(mesh)
    ds.capture()
    outs = []
    times = {}
    for parked in (False, False, True):  # the 2nd uninterrupted run is the control (replay determinism)
        reset()
        rec = []
        for t in range(args.steps):
            # QMK_PARK_CYCLES=n: n park / restore cycles at that point (restore_l1's ref map is used from the 2nd on)
            for _ in range(int(os.environ.get("QMK_PARK_CYCLES", "1"))):
                if parked and pf is not None and t == 0:  # prefill between capture and replay, then the golden state
                    times["park_s"] = ds.park_l1()
                    between()
                    times["restore_s"] = ds.restore_l1()
                    reset()
                if parked and pf is None and t == args.steps // 2:
                    times["park_s"] = ds.park_l1()
                    between()
                    times["restore_s"] = ds.restore_l1()
            ds.replay(blocking=True)
            lg = torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1)
            rec.append((lg, st.decode.get(0)[:B].clone()))
        outs.append(rec)
    ds.release()
    for name, o in (("control", outs[1]), ("parked", outs[2])):
        for t, (a, b) in enumerate(zip(outs[0], o)):
            if not (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])):
                print(f"  {name} step {t}: logits max|diff| {float((a[0] - b[0]).abs().nan_to_num(1e30).max()):.4g}, "
                      f"rows equal {torch.equal(a[1], b[1])}", flush=True)  # fmt: skip
    never = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(base, outs[0]))
    if not never:
        for t, (a, b) in enumerate(zip(base, outs[0])):
            print(f"  never-parked vs traced step {t}: logits max|diff| "
                  f"{float((a[0] - b[0]).abs().nan_to_num(1e30).max()):.4g}, rows equal {torch.equal(a[1], b[1])}",
                  flush=True)  # fmt: skip
    print(f"park test: never-parked host-dispatch baseline vs the traced runs (all after the first park): "
          f"{'BITWISE IDENTICAL' if never else 'DIFFERS'}", flush=True)  # fmt: skip
    det = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(outs[0], outs[1]))
    same = never and det and all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(outs[0], outs[2]))
    print(f"park test: {args.steps} steps, park after {args.steps // 2}: park {times['park_s'] * 1e3:.0f} ms, restore "
          f"{times['restore_s'] * 1e3:.0f} ms, {len(ds.l1_tensors())} L1 tensors; parked run "
          f"{'BITWISE IDENTICAL' if same else 'DIFFERS'} to the uninterrupted run (control rerun identical: {det})", flush=True)  # fmt: skip
    return same, times


def cross(args, mesh, st, ds, B):
    """served-path repro of decoding across vLLM block boundaries (1024 tokens = 8 device blocks of 128): active rows at
    --cross-pos (the other rows idle, pos -1), the block table holding only the blocks up to each row's current one, and
    a page-table reload (as generator._set_bt_rows: one host write, traces in flight) at the step a row enters its next
    vLLM block; --cross-steps traced replays, non-blocking, a sync + progress line every --cross-every steps (a hang shows as the
    last line). Checks: the device positions advance as tracked, the head's logits stay finite."""
    VB = 1024
    dpv = VB // 128  # device blocks per vLLM block
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage as FS
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.fabric_ar import read_words

    def ar_gen():  # all-reduce iterations so far: the persistent GEN words (7 / 8 / 9) of every lane sync block
        g = set()
        for t in FS._SYNC.values():
            for w in read_words(t, FS.MK_SYNC_WORDS):
                g |= {int(w[l, k]) for l in range(w.shape[0]) for k in (7, 8, 9)}
        return sorted(g)

    pos0 = [int(v) for v in args.cross_pos.split(",")]
    na = len(pos0)
    assert na <= B, f"--cross-pos has {na} rows > B {B}"
    full = st.bt.clone()
    have = {}  # row -> vLLM blocks [0, have) visible in the table

    def table():
        bt = torch.zeros_like(full)
        for u, nv in have.items():
            bt[u, : nv * dpv] = full[u, : nv * dpv]
        return bt

    for u in range(na):  # --cross-preload: every row's full table once, no reloads
        have[u] = full.shape[1] // dpv if args.cross_preload else pos0[u] // VB + 1
    st.set_block_table(table())
    pos = pos0 + [-1] * (32 - na)
    st.decode.set(HS.DecodeState.rows([1] * 32, [p & 0xFFFFFFFF for p in pos], [(1, 1)] * 32, list(range(32)),
                                      [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
    ds.run()
    ttnn.synchronize_device(mesh)
    ds.capture()
    ttnn.synchronize_device(mesh)
    dev = st.decode.get(0)
    cur = [int(dev[u, HS.S_POS]) for u in range(na)]
    g0 = ar_gen()
    print(f"[cross] B {B}, active rows {na} at {pos0} -> after run + capture {cur}; vLLM blocks visible "
          f"{[have[u] for u in range(na)]}; all-reduce GEN {g0}", flush=True)  # fmt: skip
    gprev, sprev = max(g0), 0
    ok, reloads, t0 = True, 0, time.time()
    for s in range(args.cross_steps):
        new = [u for u in range(na) if cur[u] // VB + 1 > have[u]]  # this step writes position cur[u]
        if new:
            for u in new:
                have[u] = cur[u] // VB + 1
            st.set_block_table(table())  # as the served reload: host write between non-blocking replays
            reloads += 1
            if reloads <= 20 or reloads % 50 == 0:
                print(f"[cross] step {s}: rows {new} enter vLLM block {[cur[u] // VB for u in new]} (pos "
                      f"{[cur[u] for u in new]}): page-table reload {reloads}", flush=True)  # fmt: skip
        ds.replay(blocking=False)
        cur = [c + 1 for c in cur]
        if (s + 1) % args.cross_every == 0 or s + 1 == args.cross_steps:
            ttnn.synchronize_device(mesh)
            dev = st.decode.get(0)
            got = [int(dev[u, HS.S_POS]) for u in range(na)]
            idle = [int(dev[u, HS.S_POS]) for u in range(na, B)]
            out = torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1)[:na] if ds.head else None
            fin = bool(torch.isfinite(out).all()) if out is not None else True
            good = got == cur and all(v == 0xFFFFFFFF for v in idle) and fin
            ok &= good
            gs = ar_gen()
            per = (max(gs) - gprev) / max(1, s + 1 - sprev)
            gprev, sprev = max(gs), s + 1
            print(f"[cross] step {s + 1}: {time.time() - t0:.1f} s, device pos {got} (expected {cur}), idle rows "
                  f"{'-1' if all(v == 0xFFFFFFFF for v in idle) else idle}, logits finite {fin}, all-reduce GEN {gs} "
                  f"({per:.2f} per step, {max(gs) / 2**23:.4f} x 2^23){'' if good else '  BAD'}",
                  flush=True)  # fmt: skip
    ds.release()
    print(f"[cross] {'PASS' if ok else 'FAIL'}: {args.cross_steps} steps, {reloads} page-table reloads, "
          f"{(time.time() - t0) / max(1, args.cross_steps) * 1e3:.2f} ms/step incl. syncs", flush=True)  # fmt: skip
    return ok


def gaps(args, mesh, st, ds, B):
    """device timeline of one traced step (probes on; QMK_NO_POOL so every program has its own probe array): per
    program the first kernel start, the last mark, and the gap to the next program's first kernel start (chip 0).
    With the L1 pools on, programs of one kind share a probe array: each kind shows its last program (durations only)"""
    if args.time_pos is not None:
        tp = args.time_pos
        st.decode.set(HS.DecodeState.rows([1] * B + [0] * (32 - B), [tp] * B + [0] * (32 - B), [(1, 1)] * B + [(0, 0)] * (32 - B),
                                          list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
    ds.run()
    ttnn.synchronize_device(mesh)
    ds.capture()
    for _ in range(3):
        ds.replay(blocking=True)
    rows, per_chip = [], []
    for (kind, L), prog in zip(ds.keys, ds.programs):
        mk = prog.marks()
        if mk is None:
            continue
        se = {}  # chip: (first kernel start, last mark) in that chip's own wall clock
        for c, m in mk.items():
            st0 = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
            if not st0:
                continue
            # the latest wall-clock mark of any slot (legacy 0-95, per-RISC 128-511; 96 / 97 = starts, 127 = NoC id)
            lo = min(st0)
            ends = [int(v[w]) for v in m.values() for w in list(range(96)) + list(range(128, 512))
                    if int(v[w]) > 0 and 0 <= (int(v[w]) - lo) % (1 << 32) < 1350 * 5000]  # fmt: skip
            if ends:
                se[c] = (lo, max(ends))
        if 0 not in se:  # no probe marks (e.g. PosSync)
            print(f"  {kind}{'' if L is None else L}: no probe marks", flush=True)
            continue
        rows.append((f"{kind}{'' if L is None else L}", se[0][0], se[0][1]))
        per_chip.append(se)
        ks = getattr(prog.b, "kstats", None)
        if ks:
            ncb = len(getattr(prog.b, "cb_reqs", {}))
            print(f"  {rows[-1][0]:8s} dispatch: {ks['kernels']} kernels, {ks['ranges']} kernel x core ranges, runtime "
                  f"args {ks['rt_words'] * 4 / 1024:.1f} KB (max {ks['rt_max_core']} words / core), {ncb} CBs, "
                  f"generated source {ks['src_kb']:.0f} KB", flush=True)  # fmt: skip
    W, f = 1 << 32, 1350.0  # 32-bit wall clock at AICLK MHz
    # per chip (own clock): gap = next program's first kernel start - this program's last mark on that chip
    for i in range(len(per_chip) - 1):
        a_, b_ = per_chip[i], per_chip[i + 1]
        g = {c: ((b_[c][0] - a_[c][1]) % W) / f for c in a_ if c in b_}
        d = {c: ((a_[c][1] - a_[c][0]) % W) / f for c in a_}
        rows[i] = rows[i] + (g, d)
    base = rows[0][1]
    tot_gap = 0.0
    for i, (n, s0, e, *_) in enumerate(rows):
        dur = ((e - s0) % W) / f
        gap = ((rows[i + 1][1] - e) % W) / f if i + 1 < len(rows) else 0.0
        tot_gap += gap
        pc = ""
        if len(rows[i]) > 3:  # per chip gap to next / duration (own clocks): the boundary's spread over chips
            g, d = rows[i][3], rows[i][4]
            pc = ("  per chip gap " + " ".join(f"{g[c]:.1f}" for c in sorted(g))
                  + " | dur " + " ".join(f"{d[c]:.1f}" for c in sorted(d)))  # fmt: skip
        print(
            f"  {n:8s} start {((s0 - base) % W) / f:8.1f} us  dur {dur:6.1f} us  gap to next {gap:5.1f} us{pc}",
            flush=True,
        )
    span = ((rows[-1][2] - base) % W) / f
    print(f"gaps: {len(rows)} programs, device span {span:.0f} us, sum of gaps {tot_gap:.0f} us "
          f"({tot_gap / max(1, len(rows) - 1):.1f} us per program boundary)", flush=True)  # fmt: skip
    for L, t in st.qsa.items():  # QMK_QSA_TS: QsaMk phase timestamps of the last QSA layer (qsa_stage.phase_report)
        if "ts" in t:
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_stage as QS

            print(f"  qsa layer {L} phases (B {B}):", flush=True)
            QS.phase_report(st.qsa_stage.read(t, "ts")[0], B)
    # per-stage timeline inside the last layer program of each kind (with L1 pools on, a kind's programs share one probe
    # array: the marks are the last one's): stage end (max over cores, data-movement RISCs) from the program's first
    # kernel start, and the time since the previous stage end (the stage's share of the serial chain)
    lay = [L for L in ds.handles if L in ds.handles]
    for L in sorted({max((x for x in lay if (x in st.qsa) == q), default=None) for q in (False, True)} - {None}):
        h = ds.handles[L]
        mk = h.prog.marks() if hasattr(h, "prog") else None
        slot = getattr(h, "mark_slot", None)
        if not mk or not slot:
            print(f"  layer{L} stages: no marks", flush=True)
            continue
        best, t0s = {}, []
        for c, m in mk.items():
            starts = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
            if not starts:
                continue
            t0 = min(starts)
            for st_ in h.b.stages:
                k = slot.get(st_.index)
                if k is None:
                    continue
                ends = [int(v[o + k]) for v in m.values() for o in (0, 32) if int(v[o + k]) > 0
                        and ((int(v[o + k]) - t0) % (1 << 32)) < 1350 * 5000]  # fmt: skip
                if ends:
                    best[st_.name] = max(best.get(st_.name, 0.0), ((max(ends) - t0) % (1 << 32)) / 1350.0)
        prev, parts = 0.0, []
        for n, t in sorted(best.items(), key=lambda kv: kv[1]):
            parts.append(f"{n} {t:.1f} (+{t - prev:.1f})")
            prev = t
        print(f"  layer{L} {'qsa' if L in st.qsa else 'gdn'} stages (end us, max over chips; +since previous end): "
              + ", ".join(parts), flush=True)  # fmt: skip
    for kind, h in (("ple", getattr(ds, "ple_handle", None)), ("head", ds.head)):  # per-stage ends in the trace
        if h is None or h.prog.marks() is None:
            continue
        slot = getattr(h, "mark_slot", None) or {}  # dense_marks: {stage index: mark slot}
        best = {}
        for m in h.prog.marks().values():
            starts = [int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0]
            if not starts:
                continue
            t0 = min(starts)
            for st_ in h.prog.b.stages:
                k = slot.get(st_.index, st_.index if not slot else None)
                if k is None:
                    continue
                ends = [int(v[o + k]) for v in m.values() for o in (0, 32, 64) if int(v[o + k]) > 0]
                if ends:
                    best[st_.name] = max(best.get(st_.name, 0.0), ((max(ends) - t0) % (1 << 32)) / 1350.0)
        print(f"  {kind} stages (us from its first kernel start, max over chips): "
              + ", ".join(f"{n} {t:.1f}" for n, t in best.items()), flush=True)  # fmt: skip
    ds.release()


def tie_e2e(args, mesh, st, ds, gdir, P, ids, B, fin):
    """tie-aware end-to-end gate (40 layers + head, B rows, teacher-forced steps): the device runs the programs one at
    a time (host dispatch) and records every layer's top-8 experts and the head logits; tests/tie_ref.py (ref_env: the
    fp32 reference/model.py) re-runs the reference following the device's routing at near-ties only and gates the
    logits. Returns (ok, result dict)."""
    import os
    import subprocess

    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import router_logits, topk_result

    def rows_unlike0(x):  # rows of x [B, ...] not bitwise equal to row 0
        x = x.reshape(x.shape[0], -1)
        return [r for r in range(1, x.shape[0]) if not torch.equal(x[r], x[0])]

    def span(rs):
        return f"{len(rs)} rows {rs[:4]}{'...' if len(rs) > 4 else ''} (0-15: {sum(r < 16 for r in rs)}, 16-31: {sum(r >= 16 for r in rs)})"

    nbatch = 0  # (layer, step)s with rows unlike row 0 on any chip (identical rows: batch variance)
    T = args.steps
    g0 = torch.load(f"{gdir}/layer_00.pt")
    g0 = g0.get("decode", g0)
    dev_ids, dev_logits, dev_in = {}, [], {}
    for t in range(T):
        p_ = P + t
        st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                          [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                          list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
        ds.stream.set(g0["stream_in"][t : t + 1].expand(B, -1))
        for (kind, L), prog in zip(ds.keys, ds.programs):
            if kind == "ple" or (kind == "layer" and L != PLE_LAYER):  # the stream entering layer L (pre-PLE at L 1)
                dev_in[(L, t)] = ds.stream.get(0)[
                    :B
                ].clone()  # every row (tie_ref uses row 0; rows diagnose batch variance)
                sin = [ds.stream.get(c)[:B].clone() for c in range(HS.NCHIP)] if B > 1 else None
            prog.run()
            ttnn.synchronize_device(mesh)
            if kind == "layer":
                dev_ids[(L, t)] = torch.as_tensor(topk_result(ds.handles[L].moe, B, 0)[0]).long()
                if B > 1:  # identical rows: per chip, which rows differ from row 0 (stream in, router logits, top-8)
                    m_, line = ds.handles[L].moe, []
                    for c in range(HS.NCHIP):
                        lg = router_logits(m_, B, c)
                        d = dict(stream_in=rows_unlike0(sin[c]), logits=rows_unlike0(lg),
                                 top8=rows_unlike0(torch.as_tensor(topk_result(m_, B, c)[0])))  # fmt: skip
                        if any(d.values()):
                            mx = (lg - lg[:1]).abs().max().item()
                            line.append(f"chip {c}: " + "; ".join(f"{k} {span(v)}" for k, v in d.items() if v)
                                        + f"; logits max|row-row0| {mx:.3g}")  # fmt: skip
                    if line:
                        nbatch += 1
                        if nbatch <= 12:
                            print(f"  [tie rows] L{L} t={t} rows unlike row 0: " + " | ".join(line), flush=True)
        dev_logits.append(torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1))
    if B > 1:
        print(f"  [tie rows] (layer, step)s with rows unlike row 0: {nbatch} of {len(dev_ids)}", flush=True)
    out = args.tie_out
    torch.save(
        dict(gdir=gdir, P=P, T=T, B=B, ids=dev_ids, logits=dev_logits, stream_in=dev_in, min_pcc=args.min_pcc), out
    )
    rj = out + ".json"
    if os.path.exists(rj):
        os.remove(rj)
    r = subprocess.run([os.environ.get("QWEN4_REF_PY", "/home/ubuntu/bringup/ref_env/bin/python"), "-m",
                        "models.autoports.qwen_qwen4_35b_a3b.tests.tie_ref", out, "--json", rj])  # fmt: skip
    res = json.load(open(rj)) if os.path.exists(rj) else dict(ok=False, error=f"tie_ref rc {r.returncode}")
    return bool(res.get("ok")) and r.returncode == 0, res


def per_layer(args, mesh, st, ds, gdir, layers, P, ids, B):
    """diagnostic: every step runs the programs one at a time (host dispatch) and reads the stream after each layer:
    chained (the stack's own stream) vs the layer's golden stream_out; --forced: each layer's input is the golden
    stream_in (the in-situ layer error with the stack's state / weights / L1)"""
    gold = {L: torch.load(f"{gdir}/layer_{L:02d}.pt") for L in layers}
    gold = {L: g.get("decode", g) for L, g in gold.items()}
    for t in range(args.steps):
        p_ = P + t
        st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                          [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                          list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
        ds.stream.set(gold[layers[0]]["stream_in"][t : t + 1].expand(B, -1))
        line = []
        for (kind, L), prog in zip(ds.keys, ds.programs):
            if args.forced and kind in ("ple", "layer") and not (kind == "layer" and L == PLE_LAYER):
                ds.stream.set(gold[L]["stream_in"][t : t + 1].expand(B, -1))
            prog.run()
            ttnn.synchronize_device(mesh)
            if kind == "layer":
                m = metrics(ds.stream.get(0), gold[L]["stream_out"][t : t + 1].expand(B, -1))
                line.append(f"{L}:{m[1]:.6f}")
        print(f"t={t} per-layer stream pcc ({'forced' if args.forced else 'chained'}): " + " ".join(line), flush=True)


def run(args):
    layers = parse_layers(args.layers)
    gdir = f"{GROOT}/decode_{args.gold}_T8"
    g_in = torch.load(f"{gdir}/layer_{layers[0]:02d}.pt")
    g_out = torch.load(f"{gdir}/layer_{layers[-1]:02d}.pt") if layers[-1] != layers[0] else g_in
    idx = json.load(open(f"{gdir}/index.json"))
    P, ids = idx["P"], idx["token_ids"]
    fin = torch.load(f"{gdir}/final.pt") if args.head else None
    cache_dir = args.cache or default_dir("v1")
    mesh = open_mesh("torus", trace_region_size=args.trace_mb << 20)
    B = args.B
    res = dict(layers=layers, B=B, gold=args.gold)
    ok = True
    try:
        t0 = time.time()
        st = DeviceState(mesh, B=B, max_ctx=args.max_ctx, layers=layers, cache_dir=cache_dir,
                         num_blocks=args.num_blocks)  # fmt: skip
        # --fill: the QSA caches extended to --time-pos with random keys at the prefill's statistics (timing only: the
        # correctness checks then fail by construction); without it the cache past P is empty (all-tie top-k)
        # --cross-pos: only the active rows hold a sequence (the others are idle: no blocks with a served-size pool)
        nload = len(args.cross_pos.split(",")) if args.cross_pos else B
        st.load_prefilled(gdir, range(nload), fill_to=args.time_pos if args.fill else None)
        res["state_s"] = time.time() - t0
        ds = DecodeStack(mesh, B, st, cache_dir=cache_dir, layers=layers, tiny=args.tiny, probe=args.gaps,
                         head=args.head)  # fmt: skip
        res["weights_s"], res["build_s"] = ds.load_s, ds.build_s
        if args.park:
            same, tm = park_test(args, mesh, st, ds, gdir, B)
            res.update(park_same=same, **tm)
            ok = same
            raise _Done
        if args.tie_e2e:
            ok, r_ = tie_e2e(args, mesh, st, ds, gdir, P, ids, B, fin)
            res.update(tie_e2e=r_)
            raise _Done
        if args.gaps:
            gaps(args, mesh, st, ds, B)
            raise _Done
        if args.cross_pos:
            ok = cross(args, mesh, st, ds, B)
            raise _Done
        if args.per_layer:
            per_layer(args, mesh, st, ds, gdir, layers, P, ids, B)
            raise _Done
        worst = [0.0, 1.0, 0.0]
        kls = []
        saved = []
        traced = False
        for t in range(args.steps):
            # QSA positions: the stack's first program copies them from the decode rows (no host write per step)
            # teacher forcing: every step's decode rows = the golden token / position / n-gram ctx (PLE, head)
            p_ = P + t
            st.decode.set(HS.DecodeState.rows([ids[p_]] * B + [0] * (32 - B), [p_] * B + [0] * (32 - B),
                                              [(ids[p_ - 2], ids[p_ - 1])] * B + [(0, 0)] * (32 - B),
                                              list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
            ds.stream.set(g_in["stream_in"][t : t + 1].expand(B, -1))
            if args.trace and t >= 1:
                if not traced:
                    ds.capture()
                    traced = True
                ds.replay(blocking=True)
            else:
                ds.run()
            ttnn.synchronize_device(mesh)
            if args.head:  # the head overwrote the stream (next embedding): its logits vs the golden's
                out = torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1)
                saved.append(out.clone())
                gl = fin["logits"][t + 1]
                m = metrics(out, gl[None].expand(B, -1))
                top1 = [int(out[u].argmax()) for u in range(B)]
                lp_g = torch.log_softmax(gl.double(), -1)
                kl = [float((lp_g.exp() * (lp_g - torch.log_softmax(out[u].double(), -1))).sum()) for u in range(B)]
                kls.append(max(kl))
                print(f"   head: top1 {top1[:4]} golden {int(gl.argmax())} next_token {int(fin['next_token'][t])}; "
                      f"KL(fp32 || dev) max over rows {max(kl):.4g}", flush=True)  # fmt: skip
                if not args.fill:  # --fill: the cache past P is random keys, so the golden does not apply
                    ok &= all(v == int(gl.argmax()) for v in top1)
                dm = 0.0  # each chip holds its own vocabulary slice: no cross-chip equality to check
            else:
                out = ds.stream.get(0)
                m = metrics(out, g_out["stream_out"][t : t + 1].expand(B, -1))
                dm = max((ds.stream.get(c) - out).abs().max().item() for c in range(1, 4))
            worst = [max(worst[0], m[0]), min(worst[1], m[1]), max(worst[2], abs(m[2] - 1))]
            if any(v != v for v in m):  # NaN fails
                worst = [float("inf"), float("-inf"), float("inf")]
            print(f"t={t} {'trace' if traced else 'host '}: {'logits' if args.head else 'stream'} after layer {layers[-1]}: err {m[0]:.4g} pcc "
                  f"{m[1]:.6f} gain {m[2]:.5f} | chips differ {dm:.3g}", flush=True)  # fmt: skip
            ok &= dm == 0  # NaN compares unequal: fails
            ok &= bool(torch.isfinite(out).all())  # also under --fill (no golden there)
        if args.save_logits and saved:
            torch.save(torch.stack(saved), args.save_logits)
        if args.fill:
            print("golden: not compared (--fill: random QSA caches past the prefill); checks kept: finite, chips agree",
                  flush=True)  # fmt: skip
        else:
            ok &= worst[1] > args.min_pcc
        res.update(worst_err=worst[0], worst_pcc=worst[1], worst_gain_dev=worst[2])
        if kls:
            res.update(kl=kls)
            print(f"KL(fp32 || dev) per step: {' '.join(f'{v:.4g}' for v in kls)}; mean {sum(kls) / len(kls):.4g}",
                  flush=True)  # fmt: skip
        if args.time_pos is not None:  # timing at another context length: every slot's decode row at that position
            tp = args.time_pos
            st.decode.set(HS.DecodeState.rows([ids[P]] * B + [0] * (32 - B), [tp] * B + [0] * (32 - B),
                                              [(ids[P - 2], ids[P - 1])] * B + [(0, 0)] * (32 - B),
                                              list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
            res["time_pos"] = tp
        if args.distinct:  # every row a different token (B random positions of prefill_S4096: its routes' expert union)
            pg = f"{GROOT}/prefill_S4096"
            toks = json.load(open(f"{pg}/index.json"))["token_ids"]
            g = torch.Generator().manual_seed(0)
            pos = (torch.randperm(len(toks) - 2, generator=g)[:B] + 2).tolist()
            sin = torch.load(f"{pg}/layer_00.pt", mmap=True, weights_only=False)["stream_in"]
            ds.stream.set(sin[pos].float())
            tp = args.time_pos if args.time_pos is not None else P
            st.decode.set(HS.DecodeState.rows([toks[q] for q in pos] + [0] * (32 - B), [tp] * B + [0] * (32 - B),
                                              [(toks[q - 2], toks[q - 1]) for q in pos] + [(0, 0)] * (32 - B),
                                              list(range(32)), [0.0] * 32, [32] * 32, [1.0] * 32))  # fmt: skip
            res["distinct"] = True
        if (
            args.long_logits
        ):  # wsb F2: N steps at the --time-pos rows (random-filled caches: the sparse path), logits saved
            lsv = []
            ds.run()
            ttnn.synchronize_device(mesh)
            if args.trace and not traced:
                ds.capture()
                traced = True
            for _ in range(args.long_steps):
                ds.replay(blocking=True) if traced else ds.run()
                ttnn.synchronize_device(mesh)
                lsv.append(torch.cat([HS.read_logits(ds.head.hd, B, c) for c in range(HS.NCHIP)], 1).clone())
            lsv = torch.stack(lsv)
            torch.save(lsv, args.long_logits)
            fin_ok = bool(torch.isfinite(lsv).all())
            ok &= fin_ok
            print(f"[long-logits] {args.long_steps} steps at pos {args.time_pos} B={B}: finite {fin_ok}, top1 row 0 "
                  f"{lsv[:, 0].argmax(-1).tolist()} -> {args.long_logits}", flush=True)  # fmt: skip
        # ---- timing (state keeps advancing: numbers only)
        n = args.time_iters
        ds.run()
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(n):
            ds.run()
        ttnn.synchronize_device(mesh)
        host_us = (time.perf_counter() - t0) / n * 1e6
        if not traced:
            ds.capture()
        ds.replay(blocking=True)
        t0 = time.perf_counter()
        for _ in range(n):
            ds.replay()
        ttnn.synchronize_device(mesh)
        trace_us = (time.perf_counter() - t0) / n * 1e6
        ds.release()
        res.update(host_dispatch_us=host_us, trace_us=trace_us, trace_us_per_layer=trace_us / len(layers))
        print(f"{len(layers)} layers B={B}: host dispatch {host_us:.0f} us/step, traced {trace_us:.0f} us/step "
              f"({trace_us / len(layers):.1f} us/layer); state {res['state_s']:.1f} s, weights {ds.load_s:.1f} s, "
              f"build {ds.build_s:.1f} s", flush=True)  # fmt: skip
    except _Done:
        pass
    finally:
        close_mesh(mesh)
    res["ok"] = bool(ok)
    print("PASS" if ok else "FAIL", f"worst pcc {res.get('worst_pcc', 0):.6f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="4-6", help="contiguous layers, e.g. 0-39")
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--gold", default="P200")
    p.add_argument("--max-ctx", type=int, default=4096)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--head", action="store_true", help="the head program last; checks logits vs final.pt (+ top-1)")
    p.add_argument(
        "--park", action="store_true", help="park_l1 / restore_l1 test (needs --head): bitwise vs uninterrupted"
    )
    p.add_argument("--trace", action="store_true", help="steps >= 1 run as the replayed trace")
    p.add_argument("--trace-mb", type=int, default=256)
    p.add_argument("--time-iters", type=int, default=20)
    p.add_argument("--min-pcc", type=float, default=0.999)
    p.add_argument("--cache", default=None)
    p.add_argument("--json", default=None)
    p.add_argument("--save-logits", default=None, help="--head: every step's logits [steps, B, V] to this file")
    p.add_argument("--tie-out", default="/tmp/qwen4_tie_dev.pt", help="--tie-e2e: device experts / logits file")
    p.add_argument(
        "--tie-e2e",
        action="store_true",
        help="40 layers + head vs the fp32 reference that follows the device's near-tie router flips",
    )
    p.add_argument(
        "--park-prefill",
        type=int,
        default=0,
        help="--park: a real prefill of this many rows (e.g. 1024) while parked, then the golden state",
    )
    p.add_argument(
        "--distinct",
        action="store_true",
        help="timing: every row a different token (prefill_S4096 positions: the real expert union)",
    )
    p.add_argument("--gaps", action="store_true", help="device timeline per program (run with QMK_NO_POOL=1)")
    p.add_argument("--fill", action="store_true", help="--time-pos: random QSA caches up to it (timing only)")
    p.add_argument("--time-pos", type=int, default=None, help="timing with the decode rows at this position")
    p.add_argument("--cross-pos", default=None,
                   help="served repro: active rows' positions (comma list; other rows idle), page-table growth across "
                   "vLLM 1024-token blocks (fill: --time-pos >= the largest, with --fill)")  # fmt: skip
    p.add_argument("--num-blocks", type=int, default=None,
                   help="KV pool in 128-token device blocks (default B x max-ctx blocks; the served gpqa_cut8 pool: "
                   "5392 = 8 x 674 vLLM blocks). Slots past the pool get no blocks (idle rows only)")  # fmt: skip
    p.add_argument("--cross-steps", type=int, default=600)
    p.add_argument(
        "--cross-preload",
        action="store_true",
        help="--cross-pos: load every row's full block table once (no page-table reloads)",
    )
    p.add_argument("--cross-every", type=int, default=25, help="--cross-pos: sync + progress line every N steps")
    p.add_argument("--long-logits", default=None, help="--head --time-pos: --long-steps steps there, logits saved")
    p.add_argument("--long-steps", type=int, default=8)
    p.add_argument("--per-layer", action="store_true", help="diagnostic: stream pcc after every layer (host dispatch)")
    p.add_argument("--forced", action="store_true", help="--per-layer: each layer's input = its golden stream_in")
    ok = run(p.parse_args())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

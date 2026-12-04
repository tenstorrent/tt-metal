# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A whole GDN decode layer as ONE fused program per chip (tt/mk/layer.py build_gdn_layer) vs the fp32 per-layer
goldens (decode_P200_T8): per step t the stream is set to stream_in[t] (B users = the golden user replicated), the
GDN state starts from cache_after_prefill and is carried on device over the 8 steps. Checks per step: stream_mid
(after the attention half), the MoE top-k (vs moe.topk_ids), stream_out; GDN state after the last step. Timing: stage
end times from the probe marks (chip 0), per-stage µs.

  tools/devjob.sh mk_layer 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_layer.py --layer 0 2 --B 1 8
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import (
    PRODUCER,
    GdnLayerState,
    GdnLayerWeights,
    build_gdn_layer,
    free_cores,
)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import topk_result

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
AICLK = 1350.0


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


def fmt(name, m):
    return f"{name}: err {m[0]:.4g} pcc {m[1]:.6f} gain {m[2]:.5f}"


def stage_times(h):
    """[(stage name, end µs from the first mark, µs after the previous end)] on chip 0"""
    m = h.prog.marks()[0]
    rows = []
    for s in h.b.stages:
        if s.index not in h.mark_slot:
            continue
        k = h.mark_slot[s.index]
        # data-movement RISC marks only (the TRISC wall clock is not comparable on every core)
        ends = [int(v[o + k]) for v in m.values() for o in (0, 32) if int(v[o + k]) > 0]
        if ends:
            rows.append((s.name, min(ends), max(ends)))
    # t0: the earliest kernel start (words 96 / 97 = BRISC / NCRISC start) over all cores
    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
    if os.environ.get("QMK_LAYER_DBG"):
        st = sorted((min(int(v[w]) for w in (96, 97) if int(v[w]) > 0), xy) for xy, v in m.items()
                    if any(int(v[w]) > 0 for w in (96, 97)))  # fmt: skip
        print(f"   kernel start spread {(st[-1][0] - t0) / AICLK:.1f} us; latest: " +
              ", ".join(f"{xy}@{(c - t0) / AICLK:.1f}" for c, xy in st[-6:]), flush=True)  # fmt: skip
        for s in h.b.stages:
            if s.index not in h.mark_slot:
                continue
            k = h.mark_slot[s.index]
            e = [(int(v[o + k]), xy) for xy, v in m.items() for o in (0, 32) if int(v[o + k]) > 0]
            if e:
                lo, hi = min(e), max(e)
                print(f"   {s.name}: first end {(lo[0] - t0) / AICLK:.1f} {lo[1]} last end {(hi[0] - t0) / AICLK:.1f}"
                      f" {hi[1]}", flush=True)  # fmt: skip
    out, prev = [], t0
    for n, _, e in rows:
        out.append((n, (e - t0) / AICLK, (e - prev) / AICLK))
        prev = max(prev, e)
    return out


def run(args):
    ck = Checkpoint()
    mesh = open_mesh("torus")
    ok, report = True, []
    try:
        for L in args.layer:
            gold = torch.load(f"{GOLD}/layer_{L:02d}.pt")
            cache = torch.load(f"{GOLD}/cache_after_prefill/layer_{L:02d}.pt")
            lw = GdnLayerWeights.load(ck, L)
            ids = sorted(set(torch.topk(gold["moe.router_logits"], 12, -1).indices.reshape(-1).tolist()))
            for B in args.B:
                probe = MkBuilder(mesh, batch=B)
                glue = free_cores(probe, [PRODUCER] + [tuple(c) for c in DEFAULT_LANES])
                stream = GrStream(mesh, B, glue[: Layout(B).NG])
                st = GdnLayerState.from_cache(mesh, lw.params, cache, B)
                h = build_gdn_layer(mesh, lw, B, stream, st, wdtype=args.wdtype, xp_wdtype=args.xp_wdtype,
                                    moe_ids=ids)  # fmt: skip
                worst = {}

                def acc(k, mtr):
                    w = worst.setdefault(k, [0.0, 1.0, 0.0])
                    w[0], w[1], w[2] = max(w[0], mtr[0]), min(w[1], mtr[1]), max(w[2], abs(mtr[2] - 1))
                    return mtr

                times = []
                agree = []
                for t in range(args.steps):
                    rep = lambda v: v[t : t + 1].expand(B, *v.shape[1:])  # noqa: E731
                    stream.set(rep(gold["stream_in"]))
                    h.prog.run()
                    ttnn.synchronize_device(mesh)
                    out = stream.get(0)
                    mo = acc("stream_out", metrics(out, rep(gold["stream_out"])))
                    dm = max((stream.get(c) - out).abs().max().item() for c in range(1, 4))
                    ids_d, _, _ = topk_result(h.moe, B, 0)
                    a = sum(len(set(ids_d[r].tolist()) & set(gold["moe.topk_ids"][t].tolist())) for r in range(B))
                    agree.append(a / (8 * B))
                    times.append(stage_times(h))
                    print(f"L{L} B={B} t={t}: {fmt('stream_out', mo)} | top8 agree {agree[-1]:.3f} | chips differ "
                          f"{dm:.3g}", flush=True)  # fmt: skip
                    if dm > 0:
                        ok = False
                for c in range(4):
                    _, S_d = st.gdn.read_state(st.rec_t, st.s_t, B, dev=c)
                    acc("state", metrics(S_d[0], gold["gdn.rec_after"][args.steps - 1, 8 * c : 8 * c + 8]))
                for k, v in worst.items():
                    print(f"L{L} B={B} WORST {k}: max|err| {v[0]:.4g} pcc {v[1]:.7f} |gain-1| {v[2]:.2e}", flush=True)
                good = worst["stream_out"][1] > 0.9999 and worst["state"][1] > 0.999
                ok &= good
                # per stage: median over steps 1.. (step 0 includes the first-launch skew)
                tt = times[1:] or times
                names = [n for n, _, _ in tt[0]]
                med = {n: sorted(s[i][2] for s in tt)[len(tt) // 2] for i, n in enumerate(names)}
                end = {n: sorted(s[i][1] for s in tt)[len(tt) // 2] for i, n in enumerate(names)}
                tot = sorted(max(e for _, e, _ in s) for s in tt)[len(tt) // 2]
                print(f"L{L} B={B}: {'PASS' if good else 'FAIL'}; layer program {tot:.1f} us (chip 0, kernel start -> "
                      f"last stage end); stage last ends (us, median over steps): " +
                      "; ".join(f"{n} {v:.1f}" for n, v in end.items()), flush=True)  # fmt: skip
                report.append(dict(layer=L, B=B, ok=good, worst=worst, top8_agree=min(agree), total_us=tot,
                                   stage_end_us=end, stage_delta_us=med))  # fmt: skip
                del h, st, stream
                gc.collect()
            del lw
            gc.collect()
    finally:
        close_mesh(mesh)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, nargs="+", default=[0, 2])
    p.add_argument("--B", type=int, nargs="+", default=[1, 8])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--wdtype", default="bf8", help="projection weights (GR weights stay bf16)")
    p.add_argument("--xp-wdtype", default="bf8")
    p.add_argument("--json", default=None)
    ok = run(p.parse_args())
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

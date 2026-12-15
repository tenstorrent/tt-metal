# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E2 per-chip rank program (DFLASH2_PLAN.md K-E, phase 2): ONE tp rank of the fused Dflash2 draft round ON ITS OWN CHIP, B = 4 lanes, W = 8 -> D_rank.  The four chips each run this in their own process
(``ke_ge2_window.sh``); the 10 all-reduces of the round are NOT here (they are ``draft_ar.py``'s, D = max over ranks D_rank + 10 x AR).

One round = D5 (taps -> fc / hidden_norm -> K, V of all layers -> ONE ring write) + D6 (5 layers on the persistent tables, ``block_steps`` with the all-reduce yields answered by the rank's own partial: identity, no
fabric) + the rank-local selector (lm_head shard, top-16, codebook gathers, edge matmul, walk op; the cross-rank top-k merge is NOT here: host-side in ``LockstepDrafter``, a device op later).
Real draft weights (shard ``--rank`` of tp 4), a random embed / lm_head table of the real shape (``--real-tables``: the target's, like G-E1); the values do not change a program's time.

Reported (ms, one JSON + one SUMMARY line):
  eager_*   the NON-traced round, segments D5 / D6 / selector with a device sync between (the dispatch-bound number every stock-op bench so far measured)
  traced    ``begin_trace_capture`` of ONE round (tables staged before; nothing allocates or writes the host inside) replayed back to back: the device time D_rank   [the G-E2 number]
  traced_restage   the same with ``stage_round`` (the host writes of the per-round tables) before every replay: the stage-1 loop's per-round cost (K-B2 chains these on the device)
A failing capture is reported (``trace_error``) and the eager numbers stand; exit 0 iff the round ran.

    bin/chips.sh run ke_ge2 -- env TT_VISIBLE_DEVICES=<c> TT_MESH_GRAPH_DESC_PATH=<p150 descriptor> python <this file> --rank <c> --label L      (ke_ge2_window.sh does this for the 4 chips)
    python <this file> --tiny --no-trace        # plumbing check on the simulator (the tiny tp-4 fixture of draft_sim_check)
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
G0 = "/home/ttuser/ssinghal/qwen4_program/g0"

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="ge2")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--lanes", type=int, default=4)
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--eager", type=int, default=10, help="non-traced rounds timed")
ap.add_argument("--replays", type=int, default=100, help="trace replays per window (5 windows)")
ap.add_argument("--trace-mb", type=int, default=512)
ap.add_argument("--no-trace", action="store_true")
ap.add_argument(
    "--real-tables",
    action="store_true",
    help="the target's embed / lm_head (G-E1's loader); default: random tables of the real shape",
)
ap.add_argument(
    "--tiny", action="store_true", help="the simulator fixture (tests/draft_sim_check.CFG_TP4, synthetic weights)"
)
ap.add_argument(
    "--mm-tiles",
    type=int,
    default=0,
    help="FusedOpts.mm_tiles: explicit 1D-mcast weight matmul configs, ~T weight tiles in flight (0 = stock)",
)
ap.add_argument(
    "--norm-cores",
    type=int,
    default=0,
    help="FusedOpts.norm_cores: sharded [32, 2048] rms_norm over N cores (0 = stock, 1 core)",
)
ap.add_argument(
    "--attn-mm",
    action="store_true",
    help="FusedOpts.attn_mm: QK^T + mask add + softmax + PV instead of the stock flash SDPA",
)
ap.add_argument("--attn-bf16", action="store_true", help="with --attn-mm: bf16 scores / probabilities (default fp32)")
ap.add_argument(
    "--head-bf8",
    action="store_true",
    help="FusedOpts.head_bf8: the selector's lm_head shard in bfloat8_b (the target's production FinalHead)",
)
ap.add_argument("--out", default=None, help="JSON path (default g0/ke_ge2_<label>_r<rank>.json)")
args = ap.parse_args()
B, K, TP = args.lanes, args.k, args.tp
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft  # noqa: E402

if args.tiny:
    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
else:
    cfg = DraftConfig.from_json(f"{G0}/draft")
    raw = load_raw(f"{G0}/draft")
per = cfg.vocab // TP
g = torch.Generator().manual_seed(5)
if args.real_tables:
    sys.path.insert(0, G0)
    import eval_al as E

    emb, head = (t.clone() for t in E.load_target_tables())
else:
    emb = (torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(per, cfg.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = torch.cat([head] * TP)  # rank r slices [r * per, (r + 1) * per)
say(f"weights + tables loaded (hidden {cfg.hidden}, ring {cfg.ring_slots}, vocab shard {per})")

dev = open_dev(0 if args.no_trace else args.trace_mb)
emb_t = ttnn.from_torch(
    emb.to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
OPTS = FusedOpts(
    mm_tiles=args.mm_tiles,
    norm_cores=args.norm_cores,
    attn_mm=args.attn_mm,
    attn_fp32=not args.attn_bf16,
    head_bf8=args.head_bf8,
)
rk = DraftFused(
    dev,
    shard_weights(raw, cfg, TP, args.rank),
    cfg,
    lanes=B,
    embed=emb_t,
    lm_head_shard=head[args.rank * per : (args.rank + 1) * per],
    opts=OPTS,
)
say("rank uploaded")

# a mid-decode round: lanes far into their contexts (the window mask is the real pattern), ADV 8 / 5 / 3 / 8 (cold lanes are not slower)
base = 2 * cfg.window
p = [base + 37 * u for u in range(B)]
adv = [8, 5, 3, 8][:B] + [8] * max(0, B - 4)
T = build_tables(cfg, B, p, [p[u] + adv[u] for u in range(B)], rk.s.q_heads)
anchors = torch.randint(
    0, per, (B,), generator=g
)  # < the shard: the rank-local selector gathers its own codebook shard
blk = torch.full((B, LANE_ROWS), cfg.mask_id, dtype=torch.long)
blk[:, 0] = anchors
ids = blk.reshape(-1)
taps = rk.up(torch.randn(1, 1, B * LANE_ROWS, cfg.ntaps * cfg.hidden, generator=g) * 0.7)


def stage():
    rk.stage_round(T, ids, anchors)


def d5():
    rk.append(taps, None)


def d6():
    gen = rk.block_steps(None, None)
    part = next(gen)
    while True:
        try:
            part = gen.send(part)  # the all-reduce is the identity here (draft_ar.py times it)
        except StopIteration as e:
            return e.value


def sel(hid):
    return rk.propose_device(hid, None, K, read=False)


def one_round():
    d5()
    return sel(d6())


def sync():
    ttnn.synchronize_device(dev)


def timed(fn):
    sync()
    t = time.perf_counter()
    r = fn()
    sync()
    return r, (time.perf_counter() - t) * 1e3


stage()
for _ in range(args.warm):  # compile every program; the cached selection matrices exist before any capture
    one_round()
    sync()
say("warm-up rounds done")
seg = {k: [] for k in ("stage", "d5", "d6", "selector", "total")}
for _ in range(args.eager):
    _, ms = timed(stage)
    seg["stage"].append(ms)
    _, ms = timed(d5)
    seg["d5"].append(ms)
    hid, ms = timed(d6)
    seg["d6"].append(ms)
    _, ms = timed(lambda: sel(hid))
    seg["selector"].append(ms)
    _, ms = timed(one_round)
    seg["total"].append(ms)
out = dict(
    label=args.label,
    rank=args.rank,
    tp=TP,
    lanes=B,
    k=K,
    tiny=args.tiny,
    eager_ms={k: round(statistics.median(v), 3) for k, v in seg.items()},
    opts=dict(
        mm_tiles=OPTS.mm_tiles,
        norm_cores=OPTS.norm_cores,
        attn_mm=OPTS.attn_mm,
        attn_fp32=OPTS.attn_fp32,
        head_bf8=OPTS.head_bf8,
    ),
)
say("eager medians (ms, dispatch-bound):", out["eager_ms"])
out["traced_ms"] = out["traced_restage_ms"] = out["trace_error"] = None
path = args.out or f"{G0}/ke_ge2_{args.label}_r{args.rank}.json"
json.dump(out, open(path, "w"))  # the eager numbers survive a crash inside the trace capture
if not args.no_trace:
    try:
        stage()
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        keep = one_round()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        sync()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        say("trace captured + replayed once")

        def window(restage):
            w = []
            for _ in range(5):
                sync()
                t = time.perf_counter()
                for _ in range(args.replays):
                    if restage:
                        stage()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                sync()
                w.append((time.perf_counter() - t) / args.replays * 1e3)
            w.sort()
            return dict(median=round(w[2], 3), min=round(w[0], 3), max=round(w[4], 3))

        out["traced_ms"] = window(False)
        out["traced_restage_ms"] = window(True)
        ttnn.release_trace(dev, tid)
        del keep
    except Exception as e:  # noqa: BLE001
        out["trace_error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"
        say("TRACE FAILED:", out["trace_error"])
close_dev(dev)
out["seconds"] = round(time.time() - t0)
json.dump(out, open(path, "w"))
tr = out["traced_ms"]
print(
    f"SUMMARY ke_ge2 {args.label} rank={args.rank} eager_total_ms={out['eager_ms']['total']} eager_d5/d6/sel={out['eager_ms']['d5']}/{out['eager_ms']['d6']}/{out['eager_ms']['selector']} "
    f"traced_ms={tr['median'] if tr else None} traced_restage_ms={out['traced_restage_ms']['median'] if out['traced_restage_ms'] else None} trace_error={out['trace_error']} {path}"
)
sys.exit(0)

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E4 (DFLASH2_PLAN.md K-E phase 3): the MESH drafter ALONE on the real 1 x 4 ring (rank r on chip r, ``ttnn.all_reduce`` on the ring, per-chip top-16 + one small host merge), REAL weights + REAL taps, B = 4 lanes,
traced; teacher-forced on the CPU trajectories of ``g0/al_<set>_tap<T>.json`` like G-E1 (same warm window, same garbage rows beyond ADV) but through the ``Drafter.step`` interface the loop uses (taps as the five [1, 1, 32, hidden] slots
written in place on the mesh: the K-G tap layout; ``MeshDrafter``, ``ttnn/draft/mesh.py``).

    bin/chips.sh run ke_ge4 -- python <this file> --label ke_ge4 [--groups "0,1,2,3;4,5,6,7"] [--rounds 48] [--trace]      (the caller holds the claim: ALL 4 chips, the ring)
    python <this file> --tiny --rounds 4        # plumbing check on the simulator: tp 4 VIEW ranks on one device (the lockstep stand-in), synthetic fixture and trajectories, gates not applied

Reported (one JSON ``g0/ke_ge4_<label>.json`` + one SUMMARY line):
  * D per round = ``step`` (enqueue of the append + block + top-16 trace, the host merge, the staging, the walk trace) + ``DraftOutput.read`` (the wait), after the taps are in place: median / p90 / max over the steady rounds of the
    teacher-forced replay, and of a BENCH loop (``--bench`` rounds with the same taps rows, ADV 1: data-independent). Host split of a round (``prof``): enqueue A, read + merge + stage, enqueue B. TARGET: median D <= 3.5 ms (G-E2b: 3.32 ms per rank incl. the 10
    ring all-reduces; here + 2 codebook all-reduces, the top-16 round trip, the split into two traces).
  * numerics: proposals equal to the CPU records ``d`` (gate: the bf16 floor 0.886, as G-E1) and the AL the device proposals give on the CPU trajectory (gate: within 0.05 of the CPU AL).
Exit 0 iff the numerics gates hold AND median bench D <= --d-target; 3 iff only the D target is missed; 1 numerics. --tiny: 0 iff it ran."""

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
ap.add_argument("--set", default="A")
ap.add_argument("--tap", default="A")
ap.add_argument("--groups", default="0,1,2,3", help="';'-separated groups of up to 4 user ids (one pass each)")
ap.add_argument("--rounds", type=int, default=48, help="rounds per lane (the CPU trajectory's first N)")
ap.add_argument("--bench", type=int, default=100, help="data-independent timing rounds after the replay")
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--fused", default="v3")
ap.add_argument(
    "--trace",
    action="store_true",
    help="capture trace A (append .. top-16) and B (codebook rows .. walk) after --warm eager rounds",
)
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--trace-mb", type=int, default=256)
ap.add_argument("--l1-small", type=int, default=4096)
ap.add_argument("--d-target", type=float, default=3.5, help="ms: the median bench D that meets the budget")
ap.add_argument("--tiny", action="store_true")
ap.add_argument(
    "--spmd",
    action="store_true",
    help="with --tiny: the REAL arrangement (one SPMD rank on the 1 x 4 ring: silicon, or the MOCK 4xP150 cluster) instead of the ViewRank stand-in on one device",
)
args = ap.parse_args()
B, K, TP = 4, args.k, 4
t0 = time.time()
FLOOR_EQ, SLACK = 0.916, 0.03  # G-E1's gate: the bf16 floor of the proposals-equal fraction


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, close_ring, open_dev, open_ring  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import FusedOpts  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, synth_draft  # noqa: E402

if args.tiny:
    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
    _g = torch.Generator().manual_seed(11)
    emb = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
    recs = {}
else:
    sys.path.insert(0, G0)
    import eval_al as E

    cfg = DraftConfig.from_json(f"{G0}/draft")
    recs = {r["user"]: r for r in json.load(open(f"{G0}/al_{args.set}_tap{args.tap}.json"))["records"]}
    emb, head = (t.clone() for t in E.load_target_tables())  # anonymous memory (an mmap'd view hangs ttnn.from_torch)
    raw = load_raw(f"{G0}/draft")


def accept_len(props, truth):
    a = 0
    for d, t in zip(props, truth):
        if d != t:
            break
        a += 1
    return a


def user_data(u):
    """(ids [n], taps [5, n, H], rec) of user u: the CPU trajectory + taps (--tiny: synthetic, a random 'trajectory')."""
    if not args.tiny:
        ids, taps = E.load_taps(f"{G0}/taps_{args.set}/u{u:02d}.pt", args.tap)
        return ids, taps, recs[u]
    g = torch.Generator().manual_seed(100 + u)
    n = 2 * cfg.window + 8 * args.rounds + 16
    ids = torch.randint(0, 900, (n,), generator=g)
    taps = (torch.randn(cfg.ntaps, n, cfg.hidden, generator=g) * 0.7).to(torch.bfloat16)
    off, rounds = 0, []
    for _ in range(args.rounds):
        a = int(torch.randint(0, 8, (1,), generator=g))
        rounds.append(
            dict(
                off=off,
                a=a,
                d=[int(x) for x in torch.randint(0, 900, (K,), generator=g)],
                t=[int(x) for x in torch.randint(0, 900, (K,), generator=g)],
            )
        )
        off += a + 1
    return ids, taps, dict(p0=2 * cfg.window, rounds=rounds)


mir = DraftMirror(raw, cfg, TP, emb, head, dt=torch.bfloat16, ar_mode="seq", conv_exact=True, score_fp32=True)
say("tables + draft weights loaded")
mesh = open_dev() if args.tiny and not args.spmd else open_ring(args.trace_mb if args.trace else 0, args.l1_small)
say("device open", mesh)
spmd = not args.tiny or args.spmd
emb_t = ttnn.from_torch(
    emb.to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=mesh,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)  # replicated on every chip (the model's own table is shared in the loop: g2_run --drafter mesh)
say("embed table uploaded")
dr = build_mesh_drafter(
    mesh,
    raw,
    cfg,
    emb_t,
    head,
    tp=TP,
    B=B,
    opts=FusedOpts.from_spec(args.fused),
    spmd=spmd,
    trace=args.trace,
    warm=args.warm,
    ks=(K,),
)
dr.profile = True
say(f"mesh drafter up: spmd={spmd} ranks={len(dr.ranks)} opts={dr.ranks[0].o}")
slots = [
    ttnn.from_torch(
        torch.zeros(1, 1, B * LANE_ROWS, cfg.hidden),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(cfg.ntaps)
]  # the K-G tap slots: persistent, rewritten in place every round (a trace captures their addresses)


def put_taps(rows):
    for j, s in enumerate(slots):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                rows[j].reshape(1, 1, B * LANE_ROWS, cfg.hidden).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            ),
            s,
        )


def timed_step(taps, rin):
    t = time.perf_counter()
    out = dr.step(taps, rin, K)
    t1 = time.perf_counter()
    props, nv = out.read()
    t2 = time.perf_counter()
    if dr.prof:
        dr.prof[-1]["words_ms"] = (t2 - t1) * 1e3  # the words readback: traced = the wait for trace B
    return props, (t2 - t) * 1e3, (t1 - t) * 1e3


res, d_replay, prof_replay = [], [], []
ring_addrs = None
rng = torch.Generator().manual_seed(11)
for g, grp in enumerate(args.groups.split(";")):
    users = [int(u) for u in grp.split(",")]
    lanes = (users + [users[-1]] * B)[:B]
    live_n = len(users)
    data = [user_data(u) for u in lanes]
    p0 = [d[2]["p0"] for d in data]
    mir.new_rings(B)
    for lane, (ids, taps, rec) in enumerate(data):  # warm window: the (verified) mirror pipeline
        m = min(p0[lane], cfg.window)
        mir.fill(taps[:, p0[lane] - m : p0[lane]], p0[lane], lane)
    dr.load_rings(mir.rings)
    ring_addrs = ring_addrs if g else dr._ring_addrs()
    assert dr._ring_addrs() == ring_addrs, "load_rings moved a ring buffer (a captured trace keeps the old address)"
    dr.dlen[:] = p0  # the rings hold [p0 - window, p0): a warm lane (lo = 0)
    dr.lo[:] = 0
    nr = [min(args.rounds, len(data[l][2]["rounds"])) if l < live_n else 0 for l in range(B)]
    n_rounds = max(nr)
    p = list(p0)
    # the first draft: no taps yet (the lane just finished prefill): anchored at p0
    anchors = np.array([int(data[l][0][p[l]]) for l in range(B)])
    props, d_ms, _ = timed_step(None, RoundIn(np.array(p), np.ones(B, np.int64), anchors, np.ones(B, bool)))
    for rnd in range(n_rounds):
        act = [l for l in range(B) if rnd < nr[l]]
        assert all(p[l] == p0[l] + data[l][2]["rounds"][rnd]["off"] for l in act), "trajectory drifted from the CPU one"
        for l in act:
            c = data[l][2]["rounds"][rnd]
            mine = [int(x) for x in props[l]]
            res.append(
                dict(
                    group=g, rnd=rnd, user=lanes[l], eq=mine == c["d"][:K],
                    pos_eq=[a == b for a, b in zip(mine, c["d"])],
                    a_dev=accept_len(mine, [int(x) for x in c["t"][:K]]), a_cpu=c["a"],
                )
            )  # fmt: skip
        adv = np.array([data[l][2]["rounds"][rnd]["a"] + 1 if l in act else 0 for l in range(B)], np.int64)
        rows = torch.zeros(cfg.ntaps, B * LANE_ROWS, cfg.hidden, dtype=torch.bfloat16)
        for l in range(B):
            for j in range(LANE_ROWS):
                rows[:, j * B + l] = (
                    data[l][1][:, p[l] + j]
                    if j < adv[l]
                    else (torch.randn(cfg.ntaps, cfg.hidden, generator=rng) * 9).to(torch.bfloat16)
                )  # rejected rows = garbage
        put_taps(rows)
        live = np.array([l in act for l in range(B)])
        x_next = np.array([int(data[l][0][p[l] + int(adv[l])]) if live[l] else 0 for l in range(B)])
        props, d_ms, enq_ms = timed_step(slots, RoundIn(np.array(p), np.maximum(adv, 1), x_next, live))
        d_replay.append(d_ms)
        prof_replay.append(dict(dr.prof[-1]))
        p = [p[l] + int(adv[l]) for l in range(B)]
        if rnd % 8 == 0 or rnd == n_rounds - 1:
            e = np.mean([r["eq"] for r in res if r["group"] == g and r["rnd"] == rnd])
            say(f"group {g} round {rnd}: proposals equal on {e:.2f} of the live lanes; D {d_ms:.2f} ms; p={p}")

# BENCH: data-independent steady D (same taps rows every round, ADV 1, all lanes live)
d_bench, prof_bench = [], []
if args.bench:
    rows = torch.stack([(torch.randn(B * LANE_ROWS, cfg.hidden, generator=rng) * 0.7) for _ in range(cfg.ntaps)]).to(
        torch.bfloat16
    )
    put_taps(rows)
    for i in range(args.bench):
        rin = RoundIn(np.array(p), np.ones(B, np.int64), np.full(B, 5, np.int64) + i % 7, np.ones(B, bool))
        props, d_ms, _ = timed_step(slots, rin)
        d_bench.append(d_ms)
        prof_bench.append(dict(dr.prof[-1]))
        p = [x + 1 for x in p]
trace_errors = dr.trace_errors
trace_unsafe = dr.trace_unsafe[
    0
]  # replays the allocation tracker flagged (TT_METAL_TRACE_ALLOC_TRACKING=1; 0 without it)
for stage in list(dr._a.values()) + list(dr._b.values()):
    stage.release()
(close_dev if args.tiny and not args.spmd else close_ring)(mesh)


def stats(x, skip):
    x = x[skip:] or x
    return dict(
        n=len(x),
        median=round(statistics.median(x), 3),
        p90=round(sorted(x)[int(0.9 * (len(x) - 1))], 3),
        max=round(max(x), 3),
        min=round(min(x), 3),
    )


skip = args.warm + 3  # the eager warm-up rounds and the capture round
host = lambda pr: {
    k: round(statistics.median(r[k] for r in pr[skip:] or pr), 3)
    for k in ("a_ms", "merge_ms", "b_ms", "read_ms", "cpu_ms", "stage_ms", "words_ms")
}  # noqa: E731
eq = float(np.mean([r["eq"] for r in res]))
pos = np.mean([r["pos_eq"] for r in res], 0).round(3).tolist()
al_dev, al_cpu = float(np.mean([r["a_dev"] + 1 for r in res])), float(np.mean([r["a_cpu"] + 1 for r in res]))
num_ok = args.tiny or (eq >= FLOOR_EQ - SLACK and abs(al_dev - al_cpu) <= 0.05)
d_med = stats(d_bench, skip)["median"] if d_bench else stats(d_replay, skip)["median"]
d_ok = args.tiny or d_med <= args.d_target
out = dict(
    label=args.label, spmd=spmd, trace=args.trace, trace_errors=trace_errors, trace_unsafe_replays=trace_unsafe, fused=args.fused, groups=args.groups, lane_rounds=len(res),
    equal_frac=eq, floor_eq=FLOOR_EQ, pos_agree=pos, al_device_on_cpu_trajectory=al_dev, al_cpu=al_cpu,
    d_replay_ms=stats(d_replay, skip), d_bench_ms=stats(d_bench, skip) if d_bench else None,
    host_split_replay_ms=host(prof_replay) if prof_replay else None, host_split_bench_ms=host(prof_bench) if prof_bench else None,
    d_target_ms=args.d_target, numerics_ok=num_ok, d_ok=d_ok, seconds=round(time.time() - t0),
)  # fmt: skip
json.dump(
    out,
    open(
        f"{os.environ.get('CLAUDE_JOB_DIR', '/tmp')}/tmp/ke_ge4_tiny.json"
        if args.tiny
        else f"{G0}/ke_ge4_{args.label}.json",
        "w",
    ),
)
print(
    f"SUMMARY ke_ge4 {args.label} spmd={int(spmd)} trace={int(args.trace)} lane_rounds={len(res)} proposals_equal={eq:.3f} (gate >= {FLOOR_EQ - SLACK:.3f}) AL device {al_dev:.3f} vs CPU {al_cpu:.3f} (gate |d| <= 0.05) "
    f"D replay {out['d_replay_ms']} bench {out['d_bench_ms']} (target median <= {args.d_target}) host split {out['host_split_bench_ms']} trace_errors={trace_errors} "
    f"{'PASS' if num_ok and d_ok else ('D_TARGET_MISSED' if num_ok else 'FAIL')}"
)
sys.exit(0 if num_ok and d_ok else (3 if num_ok else 1))

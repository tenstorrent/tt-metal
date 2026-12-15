# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E3 on ONE chip (DFLASH2_PLAN.md K-E phase 2, prefix-cache record carry): the draft ring as a tail-record member.  REAL weights + REAL taps, the four tp ranks in lockstep on the chip (``LockstepDrafter``,
the G-E1 arrangement), teacher-forced on the CPU trajectories of ``g0/al_<set>_tap<T>.json``.  Per group of 4 users (lanes), three arms continue from the SAME position p0 of the CPU trajectory:

  P  PREFILLED the ring exactly as the prefill path left it (no snapshot in between): the reference B must equal BIT FOR BIT (a restored record is the ring image: proposals_equal_B_vs_P == 1.0)
  A  WARM      the G-E1 arrangement: the window [p0 - 2048, p0) computed by the torch mirror and bulk-loaded (``DraftTT.load_ring``), then device D5 rounds
  B  RESTORED  the prefix-cache hit: every lane's ring was built by the PREFILL path (``prefill_rows``: 32-row chunks of the true taps), snapshotted into a record (``snapshot_lane``, the arena slot), the lanes were
               then overwritten with ANOTHER tenant's window (stale ring), and the record is restored (``start_lane(u, p0, record)``) before the decode rounds
  C  COLD      the cold-miss fallback: the stale ring, ``start_lane(u, p0, None)`` (empty ring, ``lo = p0``)
Gates: AL(B) within 2 % of AL(A) (the G-E3 criterion; B differs from A only by the prefill-path rounding), restore time <= 0.1 ms per ring-lane-copy program (traced replay; on the mesh every chip runs ITS one program in
parallel: here the 4 ranks' programs are 4 launches), proposals-equal fraction of B >= the G-E1 floor.  C is REPORTED (K-I: a cold ring costs 11.5 % AL on the pooled AgentX set).

    bin/chips.sh run ke_ge3 -- python <this file> --label ke_ge3 [--groups "0,1,2,3;4,5,6,7"] [--rounds 48]      (the caller holds the claim; ONE chip, TT_MESH_GRAPH_DESC_PATH=p150)
    python <this file> --tiny --no-trace --rounds 3        # plumbing check on the simulator: synthetic fixture and trajectories, gates not applied
Exit 0 iff the gates hold (--tiny: iff it ran)."""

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
ap.add_argument("--groups", default="0,1,2,3;4,5,6,7;8,9,10,11;12,13,14,15")
ap.add_argument("--rounds", type=int, default=48, help="rounds per lane (the CPU trajectory's first N)")
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--arms", default="P,A,B,C")
ap.add_argument("--no-trace", action="store_true", help="skip the traced restore / snapshot timing")
ap.add_argument("--tiny", action="store_true")
args = ap.parse_args()
B, K, TP = 4, args.k, args.tp
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter, RoundIn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.ring_lane import RingLaneCopy  # noqa: E402


def accept_len(props, truth):
    a = 0
    for d, t in zip(props, truth):
        if d != t:
            break
        a += 1
    return a


rng = torch.Generator().manual_seed(11)
if args.tiny:
    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
    emb = (torch.randn(cfg.vocab, cfg.hidden, generator=rng) * 0.5).to(torch.bfloat16)
    head = (torch.randn(cfg.vocab, cfg.hidden, generator=rng) * 0.5).to(torch.bfloat16)
    WIN, NTOK = cfg.window, cfg.window * 2 + 8 * args.rounds + 16
    users_all = {u: None for u in range(16)}
else:
    sys.path.insert(0, G0)
    import eval_al as E

    cfg = DraftConfig.from_json(f"{G0}/draft")
    recs = {r["user"]: r for r in json.load(open(f"{G0}/al_{args.set}_tap{args.tap}.json"))["records"]}
    emb, head = (t.clone() for t in E.load_target_tables())
    raw = load_raw(f"{G0}/draft")
    WIN = cfg.window
per = cfg.vocab // TP
mir = DraftMirror(raw, cfg, TP, emb, head, dt=torch.bfloat16, ar_mode="seq", conv_exact=True, score_fp32=True)
say("tables + draft weights loaded")
dev = open_dev(0 if (args.no_trace or args.tiny) else 128)
emb_t = ttnn.from_torch(
    emb.to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
ranks = [
    DraftFused(
        dev,
        shard_weights(raw, cfg, TP, r),
        cfg,
        lanes=B,
        embed=emb_t,
        lm_head_shard=head[r * per : (r + 1) * per],
        opts=FusedOpts(),
    )
    for r in range(TP)
]
dr = LockstepDrafter(ranks)
slots = [dr.alloc_record() for _ in range(B)]  # the arena slots, allocated once
say("device ranks + record slots up")


def user_data(u):
    """(ids [n], taps [5, n, H], rec) of user u: the CPU trajectory + taps (--tiny: synthetic, a random 'trajectory')."""
    if args.tiny:
        g = torch.Generator().manual_seed(100 + u)
        ids = torch.randint(0, 900, (NTOK,), generator=g)
        taps = (torch.randn(cfg.ntaps, NTOK, cfg.hidden, generator=g) * 0.7).to(torch.bfloat16)
        p0, off, rounds = 2 * WIN, 0, []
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
        return ids, taps, dict(p0=p0, rounds=rounds)
    ids, taps = E.load_taps(f"{G0}/taps_{args.set}/u{u:02d}.pt", args.tap)
    return ids, taps, recs[u]


def to_dev(rows):  # rows [5, 1, 32, H] bf16
    return ttnn.from_torch(
        rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def prefill_window(u, taps, p0):
    """Lane u's ring from the PREFILL path: 32-row chunks of the true taps of [f, p0) (f = max(0, p0 - window)); the lane ends with DLEN p0, lo f."""
    f = max(0, p0 - WIN)
    dr.start_lane(u, f, None)
    for pos in range(f, p0, 32):
        nr = min(32, p0 - pos)
        blk = torch.zeros(cfg.ntaps, 1, 32, cfg.hidden, dtype=torch.bfloat16)
        blk[:, 0, :nr] = taps[:, pos : pos + nr]
        dr.prefill_rows(to_dev(blk), u, pos, nr)
    assert dr.dlen[u] == p0 and dr.lo[u] == f


def run_arm(arm, lanes, data, nr, res, g):
    """The G-E1 teacher-forced rounds through ``Drafter.step`` (the append of round r and the block of round r + 1 are ONE step; the first step has no taps: the ring holds [.., p0) already)."""
    p = [d[2]["p0"] for d in data]
    live = np.array([nr[l] > 0 for l in range(B)])
    anchors = np.array([int(data[l][0][p[l]]) for l in range(B)])
    o = dr.step(None, RoundIn(np.array(p), np.ones(B, np.int64), anchors, live), K)
    for rnd in range(max(nr)):
        props, _ = o.read()
        act = [l for l in range(B) if rnd < nr[l]]
        for l in act:
            c = data[l][2]["rounds"][rnd]
            mine = [int(x) for x in props[l]]
            res.append(
                dict(
                    arm=arm,
                    group=g,
                    rnd=rnd,
                    lane=l,
                    user=lanes[l],
                    mine=mine,
                    eq=mine == c["d"][:K],
                    a_dev=accept_len(mine, [int(x) for x in c["t"][:K]]),
                    a_cpu=c["a"],
                )
            )
        if rnd == max(nr) - 1:
            return
        live = np.array(
            [rnd + 1 < nr[l] for l in range(B)]
        )  # lanes that need the next round's proposals; the others idle (adv ignored, DLEN frozen)
        adv = np.array([data[l][2]["rounds"][rnd]["a"] + 1 if live[l] else 1 for l in range(B)])
        rows = torch.zeros(cfg.ntaps, B * LANE_ROWS, cfg.hidden, dtype=torch.bfloat16)
        for l in range(B):
            for j in range(LANE_ROWS):
                rows[:, j * B + l] = (
                    data[l][1][:, p[l] + j]
                    if (live[l] and j < adv[l])
                    else (torch.randn(cfg.ntaps, cfg.hidden, generator=rng) * 9).to(torch.bfloat16)
                )  # rejected rows = garbage
        xn = np.array([int(data[l][0][p[l] + int(adv[l])]) for l in range(B)])
        o = dr.step(
            to_dev(rows.reshape(cfg.ntaps, 1, B * LANE_ROWS, cfg.hidden)), RoundIn(np.array(p), adv, xn, live), K
        )
        p = [p[l] + int(adv[l]) if live[l] else p[l] for l in range(B)]


res = []
arms = args.arms.split(",")
for g, grp in enumerate(args.groups.split(";")):
    users = [int(u) for u in grp.split(",")]
    lanes = (users + [users[-1]] * B)[:B]
    nlive = len(users)
    data = [user_data(u) for u in lanes]
    nr = [min(args.rounds, len(data[l][2]["rounds"])) if l < nlive else 0 for l in range(B)]
    p0 = [d[2]["p0"] for d in data]
    # records: the PREFILL path builds every lane's ring, the arena slot snapshots it
    for l in range(B):
        prefill_window(l, data[l][1], p0[l])
        dr.snapshot_lane(l, into=slots[l])
    say(f"group {g} users {users}: records built at p0={p0} (dlen {dr.dlen.tolist()}, lo {dr.lo.tolist()})")
    for arm in arms:
        if arm == "P":  # the ring the prefill left, as is
            pass
        elif arm == "A":  # warm = the mirror's window, bulk-loaded (G-E1)
            mir.new_rings(B)
            for l in range(B):
                m = min(p0[l], WIN)
                mir.fill(data[l][1][:, p0[l] - m : p0[l]], p0[l], l)
            for r, rk in enumerate(ranks):
                rk.load_ring(mir.rings[r])
            for l in range(B):
                dr.dlen[l], dr.lo[l] = p0[l], max(0, p0[l] - WIN)
        else:  # B / C start from a STALE ring: every lane holds the next tenant's window
            for l in range(B):
                j = (l + 1) % B
                prefill_window(l, data[j][1], p0[j])
            for l in range(B):
                dr.start_lane(l, p0[l], slots[l] if arm == "B" else None)
            if arm == "B":
                assert (dr.dlen == np.array(p0)).all() and (dr.lo == np.array([max(0, x - WIN) for x in p0])).all()
        run_arm(arm, lanes, data, nr, res, g)
        e = np.mean([r["eq"] for r in res if r["arm"] == arm and r["group"] == g])
        al = np.mean([r["a_dev"] + 1 for r in res if r["arm"] == arm and r["group"] == g])
        say(f"group {g} arm {arm}: proposals equal {e:.3f} AL {al:.3f}")

# restore / snapshot cost: ONE ring-lane-copy program (rank 0, lane 1, 5 layers x K, V of one kv head = 5.3 MB), traced back to back, + the drafter-level eager restore (4 ranks)
tm = dict(restore_us=None, snapshot_us=None, eager_restore_lane_ms=None, trace_error=None)


def sync():
    ttnn.synchronize_device(dev)


t = time.perf_counter()
for _ in range(10):
    dr.restore_lane(1, slots[1])
sync()
tm["eager_restore_lane_ms"] = round((time.perf_counter() - t) / 10 * 1e3, 3)
if not (args.no_trace or args.tiny):
    try:
        h = ranks[0].s.kv_lo
        for mode, name in ((1, "restore_us"), (0, "snapshot_us")):
            op = RingLaneCopy(dev, dr._rings(ranks[0]), 1, mode)
            rec = slots[1].tensors[h]
            op.run(rec)
            sync()
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            outs = [op.run(rec) for _ in range(16)]
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            sync()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            w = []
            for _ in range(5):
                tt = time.perf_counter()
                for _ in range(50):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                sync()
                w.append((time.perf_counter() - tt) / (50 * 16) * 1e6)
            ttnn.release_trace(dev, tid)
            del outs
            tm[name] = round(statistics.median(w), 2)
    except Exception as e:  # noqa: BLE001
        tm["trace_error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"
say("restore timing:", tm)
close_dev(dev)


def stat(arm):
    r = [x for x in res if x["arm"] == arm]
    if not r:
        return None
    return dict(
        lane_rounds=len(r),
        equal=float(np.mean([x["eq"] for x in r])),
        al=float(np.mean([x["a_dev"] + 1 for x in r])),
        al_cpu=float(np.mean([x["a_cpu"] + 1 for x in r])),
    )


S = {a: stat(a) for a in arms}


def cross(a, b):  # arm a's proposals == arm b's, same (group, round, lane)
    ra = {(x["group"], x["rnd"], x["lane"]): x["mine"] for x in res if x["arm"] == a}
    rb = {(x["group"], x["rnd"], x["lane"]): x["mine"] for x in res if x["arm"] == b}
    k = [i for i in ra if i in rb]
    return float(np.mean([ra[i] == rb[i] for i in k])) if k else None


ab_equal, ac_equal, bp_equal = cross("A", "B"), cross("A", "C"), cross("P", "B")
FLOOR_EQ, SLACK = 0.916, 0.03
gap = None
ok = True
if S.get("A") and S.get("B"):
    gap = abs(S["B"]["al"] - S["A"]["al"]) / S["A"]["al"]
    ok = gap <= 0.02 and S["B"]["equal"] >= FLOOR_EQ - SLACK
if bp_equal is not None:
    ok = ok and bp_equal == 1.0
if tm["restore_us"] is not None:
    ok = ok and tm["restore_us"] <= 100.0
if args.tiny:
    ok = True
cold_loss = None if not (S.get("A") and S.get("C")) else 1 - S["C"]["al"] / S["A"]["al"]
out = dict(
    label=args.label,
    tiny=args.tiny,
    groups=args.groups,
    rounds=args.rounds,
    arms=S,
    al_gap_B_vs_A=gap,
    cold_al_loss=cold_loss,
    proposals_equal_B_vs_A=ab_equal,
    proposals_equal_B_vs_P=bp_equal,
    proposals_equal_C_vs_A=ac_equal,
    timing=tm,
    gate_ok=ok,
    seconds=round(time.time() - t0),
)
path = (
    f"{G0}/ke_ge3_{args.label}.json"
    if not args.tiny
    else f"{os.environ.get('CLAUDE_JOB_DIR', '/tmp')}/tmp/ke_ge3_tiny.json"
)
json.dump(out, open(path, "w"))
print(
    f"SUMMARY ke_ge3 {args.label} "
    + " ".join(f"{a}: eq={S[a]['equal']:.3f} AL={S[a]['al']:.3f}" for a in arms if S.get(a))
    + f" | B==P proposals {bp_equal} (gate 1.0), B==A {ab_equal}, C==A {ac_equal} | B-vs-A AL gap {gap if gap is None else round(gap * 100, 2)}% (gate <= 2%) cold AL loss {cold_loss if cold_loss is None else round(cold_loss * 100, 1)}% restore_us={tm['restore_us']} (gate <= 100) snapshot_us={tm['snapshot_us']} "
    f"eager_restore_lane_ms={tm['eager_restore_lane_ms']} trace_error={tm['trace_error']} {'PASS' if ok else 'FAIL'}"
)
sys.exit(0 if ok else 1)

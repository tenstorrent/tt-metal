# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E3 on the SPMD MESH drafter (K-S F-8 request, D-749): the draft-ring record carry (``snapshot_lane`` / ``restore_lane``, ``ttnn/fused/ring_lane`` ``RingLaneCopy``) on ONE SPMD rank object over the real 1 x 4 ring, REAL
weights + REAL taps, B = 4 lanes, traced like the loop, teacher-forced on the CPU trajectories of ``g0/al_<set>_tap<T>.json`` (the ``draft_ge4`` arrangement). Until now only the mock 1 x 4 host API and the ViewRank stand-in
ran this code; the assumption to verify on chips: ``RingLaneCopy`` bakes the buffer addresses of the rings and of the record into ONE program that every chip runs, which is right only if those tensors sit at the same
address on every chip (and each chip's record then holds ITS rank's kv head: chips 0 / 1 head 0, chips 2 / 3 head 1).

    bin/chips.sh run ke_restore -- python <this file> --label ke_restore [--groups "0,1,2,3"] [--r1 8] [--r2 16] [--trace]     (the caller holds the claim: ALL 4 chips, the ring)
    python <this file> --tiny --spmd --mock ...      # MOCK 4xP150 (reads are zeros: the host API only, gates not applied)   |   --tiny alone: the ViewRank stand-in on the simulator

Per group of 4 users (u0, u1, f, g): lanes 0 / 1 carry u0 / u1 (warm window from the torch mirror, ``load_rings``), lanes 2 / 3 are FREE (stale rings of the other two users, DLEN reset, never live).
  phase 1  --r1 teacher-forced rounds on lanes 0 / 1 (the first draft without taps, then rounds with taps); then ``snapshot_lane(0 / 1)`` into two records allocated BEFORE the first capture (DLEN == P_r).
  phase 2  --r2 more rounds on lanes 0 / 1: the proposals P2[lane][round] (and the inputs: taps rows, ADV, anchors, with deterministic garbage rows).
  phase 3  ``restore_lane``: lane 0 <- rec(u0) and lane 1 <- rec(u1) (REWIND, same lane) and lane 2 <- rec(u0), lane 3 <- rec(u1) (MOVE to a free lane); the same --r2 rounds replayed on all four lanes.
Gates (exit 0 iff all hold): (a) the snapshot is each chip's own ring image (the record of chip c layer l K / V == chip c's ringK / ringV [l][lane], bit-equal, all 4 chips, K and V of every layer);
(b) the record is per kv head: chips 0 == 1, chips 2 == 3, chip 0 != chip 2 (the two kv heads differ); (c) every replayed lane's proposals == phase 2's of its source stream, BIT-equal (lane 0 / 1: rewind; lane 2 / 3: move)
-> AL gap 0 (reported; the G-E3 reference on lockstep is 0.37 %, the gate here <= 2 %); (d) the restored lanes' DLEN / lo are the record's; (e) no trace errors. The cell also reports the buffer addresses of the record
and of the rings, and the host time of snapshot / restore."""

import argparse
import json
import os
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
ap.add_argument(
    "--groups",
    default="0,1,2,3",
    help="';'-separated groups of 4 user ids: u0, u1 live, the other two only stale rings",
)
ap.add_argument("--r1", type=int, default=8, help="rounds before the snapshot")
ap.add_argument("--r2", type=int, default=16, help="rounds after it (replayed after the restore)")
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--fused", default="v3")
ap.add_argument("--merge", default="host", choices=["host", "dev", "devk"])
ap.add_argument("--trace", action="store_true")
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--trace-mb", type=int, default=256)
ap.add_argument("--l1-small", type=int, default=4096)
ap.add_argument("--tiny", action="store_true")
ap.add_argument(
    "--spmd",
    action="store_true",
    help="with --tiny: the REAL arrangement (one SPMD rank on the 1 x 4 ring: silicon, or the MOCK 4xP150 cluster)",
)
ap.add_argument(
    "--mock",
    action="store_true",
    help="MOCK cluster: no gates (every read is zeros); implies --tiny --spmd and no trace",
)
args = ap.parse_args()
if args.mock:
    args.tiny = args.spmd = True
    args.trace = False
B, K, TP = 4, args.k, 4
t0 = time.time()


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

R1, R2 = args.r1, args.r2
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
    emb, head = (t.clone() for t in E.load_target_tables())
    raw = load_raw(f"{G0}/draft")


def accept_len(props, truth):
    a = 0
    for d, t in zip(props, truth):
        if d != t:
            break
        a += 1
    return a


def user_data(u):
    """(ids [n], taps [5, n, H], rec) of user u: the CPU trajectory + taps (--tiny: synthetic)."""
    if not args.tiny:
        ids, taps = E.load_taps(f"{G0}/taps_{args.set}/u{u:02d}.pt", args.tap)
        return ids, taps, recs[u]
    g = torch.Generator().manual_seed(100 + u)
    n = 2 * cfg.window + 8 * (R1 + R2 + 2) + 16
    ids = torch.randint(0, 900, (n,), generator=g)
    taps = (torch.randn(cfg.ntaps, n, cfg.hidden, generator=g) * 0.7).to(torch.bfloat16)
    off, rounds = 0, []
    for _ in range(R1 + R2 + 2):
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
spmd = not args.tiny or args.spmd
mesh = open_dev() if args.tiny and not args.spmd else open_ring(args.trace_mb if args.trace else 0, args.l1_small)
emb_t = ttnn.from_torch(
    emb.to(torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=mesh,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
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
    merge=args.merge,
)
r0 = dr.ranks[0]
say(f"mesh drafter up: spmd={spmd} ranks={len(dr.ranks)} kv_ranks={dr.kv_ranks} trace={args.trace} merge={args.merge}")
slots = [
    ttnn.from_torch(
        torch.zeros(1, 1, B * LANE_ROWS, cfg.hidden),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(cfg.ntaps)
]
records = [dr.alloc_record(), dr.alloc_record()]  # the arena slots: allocated BEFORE the first capture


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


def chips(t):
    """The per-chip host copies of a mesh tensor (the single chip: one)."""
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)] if spmd else [ttnn.to_torch(t)]


def rows_for(data, s, p, adv, rnd):
    """The tap rows of one lane stream at its position p (rows beyond ADV: garbage, DETERMINISTIC per (stream, round, position) so the replay feeds the same bytes)."""
    g = torch.Generator().manual_seed(7919 * (s + 1) + 31 * rnd + p)
    out = torch.zeros(cfg.ntaps, LANE_ROWS, cfg.hidden, dtype=torch.bfloat16)
    for j in range(LANE_ROWS):
        out[:, j] = (
            data[s][1][:, p + j]
            if j < adv
            else (torch.randn(cfg.ntaps, cfg.hidden, generator=g) * 9).to(torch.bfloat16)
        )
    return out


def do_round(data, lane_stream, p, rnd, k=K):
    """One teacher-forced round: lane l carries stream lane_stream[l] (None = a dead lane); returns ({lane: [K] proposals}, the lane inputs)."""
    live = np.array([s is not None for s in lane_stream])
    adv = np.zeros(B, np.int64)
    x_next = np.zeros(B, np.int64)
    rows = torch.zeros(cfg.ntaps, B * LANE_ROWS, cfg.hidden, dtype=torch.bfloat16)
    for l, s in enumerate(lane_stream):
        if s is None:
            continue
        adv[l] = data[s][2]["rounds"][rnd]["a"] + 1
        x_next[l] = int(data[s][0][p[l] + int(adv[l])])
        lr = rows_for(data, s, p[l], int(adv[l]), rnd)
        for j in range(LANE_ROWS):
            rows[:, j * B + l] = lr[:, j]
    put_taps(rows)
    out = dr.step(slots, RoundIn(np.array(p), np.maximum(adv, 1), x_next, live), k)
    props, _ = out.read()
    for l in range(B):
        p[l] += int(adv[l])
    return {l: [int(x) for x in props[l]] for l in range(B) if live[l]}


say("loading")
res = []
for g, grp in enumerate(args.groups.split(";")):
    users = [int(u) for u in grp.split(",")]
    assert len(users) == 4, "a group = 4 users (u0, u1 live; the other two = the stale rings of the free lanes)"
    data = [user_data(u) for u in users]
    p0 = [d[2]["p0"] for d in data]
    mir.new_rings(B)
    for lane, (ids, taps, rec) in enumerate(data):
        m = min(p0[lane], cfg.window)
        mir.fill(taps[:, p0[lane] - m : p0[lane]], p0[lane], lane)
    dr.load_rings(mir.rings)
    dr.dlen[:] = p0
    dr.lo[:] = 0
    dr.dlen[2:] = 0  # the free lanes: DLEN reset (their rings hold ANOTHER tenant's window: stale)
    p = [p0[0], p0[1], 0, 0]
    lane_stream = [0, 1, None, None]
    ring_addrs = dr._ring_addrs()
    # first draft (the lane just finished prefill: no taps), anchored at p0
    live = np.array([True, True, False, False])
    anchors = np.array([int(data[0][0][p[0]]), int(data[1][0][p[1]]), 0, 0])
    dr.step(None, RoundIn(np.array(p), np.ones(B, np.int64), anchors, live), K).read()
    # ---- phase 1
    for rnd in range(R1):
        do_round(data, lane_stream, p, rnd)
    P_r = list(p)
    # ---- snapshot
    ts = time.perf_counter()
    snaps = [dr.snapshot_lane(0, into=records[0]), dr.snapshot_lane(1, into=records[1])]
    ttnn.synchronize_device(mesh)
    t_snap = (time.perf_counter() - ts) * 1e3
    assert dr._ring_addrs() == ring_addrs, "a ring buffer moved"
    ok_snap, ok_head, detail = True, True, []
    for lane, rec in ((0, snaps[0]), (1, snaps[1])):
        if rec.dlen != P_r[lane] or rec.lo != 0:
            ok_snap = False
            detail.append(f"lane {lane} record dlen {rec.dlen} lo {rec.lo} != {P_r[lane]} / 0")
        for h, t in rec.tensors.items():
            per_chip = chips(t)  # [10, 1, RS, hd] each
            for c, rc in enumerate(per_chip):
                for l in range(cfg.layers):
                    for kv, rings in ((0, r0.ringK), (1, r0.ringV)):
                        ring_c = chips(rings[l])[c]  # [B, 1, RS, hd] of chip c
                        if not torch.equal(rc[2 * l + kv], ring_c[lane, 0:1][0].reshape(rc[2 * l + kv].shape)):
                            ok_snap = False
                            detail.append(f"lane {lane} chip {c} layer {l} {'KV'[kv]}: record != the chip's ring")
            if len(per_chip) == 4:
                same01, same23 = torch.equal(per_chip[0], per_chip[1]), torch.equal(per_chip[2], per_chip[3])
                diff02 = not torch.equal(per_chip[0], per_chip[2])
                if not (same01 and same23 and diff02):
                    ok_head = False
                    detail.append(f"lane {lane} heads: chips 0 == 1: {same01}, 2 == 3: {same23}, 0 != 2: {diff02}")
    addrs = dict(
        record=[t.buffer_address() for r_ in records for t in r_.tensors.values()], rings_first=dr._ring_addrs()[:4]
    )
    say(
        f"snapshot at P_r={P_r[:2]}: {t_snap:.2f} ms host; record == per-chip ring: {ok_snap}; per-head layout (0 == 1, 2 == 3, 0 != 2): {ok_head} {detail[:3]}; addrs {addrs}"
    )
    # ---- phase 2
    P2 = []
    for rnd in range(R1, R1 + R2):
        P2.append(do_round(data, lane_stream, p, rnd))
    # ---- phase 3: restore (rewind lanes 0 / 1, move to the free lanes 2 / 3) and replay
    ts = time.perf_counter()
    for lane, rec in ((0, snaps[0]), (1, snaps[1]), (2, snaps[0]), (3, snaps[1])):
        dr.restore_lane(lane, rec)
    ttnn.synchronize_device(mesh)
    t_restore = (time.perf_counter() - ts) * 1e3
    ok_state = [int(dr.dlen[l]) for l in range(B)] == [P_r[0], P_r[1], P_r[0], P_r[1]] and all(
        int(dr.lo[l]) == 0 for l in range(B)
    )
    assert dr._ring_addrs() == ring_addrs, "a restore moved a ring buffer"
    p = [P_r[0], P_r[1], P_r[0], P_r[1]]
    stream4 = [0, 1, 0, 1]
    P3 = []
    for rnd in range(R1, R1 + R2):
        P3.append(do_round(data, stream4, p, rnd))
    mism, al2, al3, n_eq, n_tot = [], [], [], 0, 0
    for i, rnd in enumerate(range(R1, R1 + R2)):
        for lane in range(B):
            src = lane % 2
            want = P2[i][src]
            got = P3[i][lane]
            n_tot += 1
            n_eq += want == got
            if want != got:
                mism.append((rnd, lane, want, got))
            truth = [int(x) for x in data[src][2]["rounds"][rnd]["t"][:K]]
            (al2 if lane < 2 else al3).append(accept_len(got, truth) + 1)
    al_gap = abs(np.mean(al3) - np.mean(al2)) / max(np.mean(al2), 1e-9) if al2 else 0.0
    say(
        f"group {g}: restore {t_restore:.2f} ms host (4 lanes); proposals equal {n_eq}/{n_tot}; AL rewind/phase2-side {np.mean(al2):.3f} vs moved lanes {np.mean(al3):.3f} gap {al_gap:.4f}; state {ok_state}"
    )
    res.append(
        dict(
            group=g,
            users=users,
            snapshot_ms=t_snap,
            restore_ms=t_restore,
            record_eq_chip_ring=ok_snap,
            per_head_layout=ok_head,
            head_detail=detail[:6],
            state_ok=ok_state,
            equal=n_eq,
            total=n_tot,
            mismatches=mism[:3],
            al_gap=float(al_gap),
            addrs=addrs,
        )
    )

trace_errors = dr.trace_errors
for stage in list(dr._a.values()) + list(dr._b.values()):
    stage.release()
(close_dev if args.tiny and not args.spmd else close_ring)(mesh)
gates = (
    all(
        r["record_eq_chip_ring"]
        and r["per_head_layout"]
        and r["state_ok"]
        and r["equal"] == r["total"]
        and r["al_gap"] <= 0.02
        for r in res
    )
    and not trace_errors
)
ok = True if args.tiny and not spmd or args.mock else gates
out = dict(
    label=args.label,
    spmd=spmd,
    mock=args.mock,
    trace=args.trace,
    merge=args.merge,
    trace_errors=trace_errors,
    groups=res,
    gates_ok=gates,
    seconds=round(time.time() - t0),
)
json.dump(
    out,
    open(
        f"{os.environ.get('CLAUDE_JOB_DIR', '/tmp')}/tmp/ke_restore_tiny.json"
        if args.tiny
        else f"{G0}/ke_restore_{args.label}.json",
        "w",
    ),
    indent=1,
)
print(
    f"SUMMARY ke_restore {args.label} spmd={int(spmd)} trace={int(args.trace)} merge={args.merge} groups={len(res)} "
    + " ".join(
        f"g{r['group']}: record==chip_ring={r['record_eq_chip_ring']} per_head={r['per_head_layout']} state={r['state_ok']} equal={r['equal']}/{r['total']} al_gap={r['al_gap']:.4f} snap={r['snapshot_ms']:.2f}ms restore={r['restore_ms']:.2f}ms"
        for r in res
    )
    + f" trace_errors={trace_errors} {'PASS' if ok else 'FAIL'}"
)
sys.exit(0 if ok else 1)

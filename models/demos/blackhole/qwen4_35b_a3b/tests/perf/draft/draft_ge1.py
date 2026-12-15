# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-E1 on ONE chip (DFLASH2_PLAN.md K-E, window W3): the stock-op Dflash2 draft with REAL weights and REAL taps against the CPU reference, the four tp ranks in lockstep on the chip.

    bin/chips.sh run ke_ge1 -- python <this file> --label ke_ge1 [--groups "0,1,2,3;4,5,6,7"] [--rounds 96]      (the caller holds the claim)
    python <this file> --cpu ...        # dry run: the torch MIRROR (bf16 algebra the device runs) stands in for the device; no chip; checks the data plumbing + the expected numbers

TEACHER-FORCED on the CPU trajectory of ``g0/al_<set>_tap<T>.json``, so every round has the CPU proposal list ``d`` to compare with. One group = 4 lanes (users; fewer repeat the last as dead lanes):
  * ring warm-up: the window [p0 - 2048, p0) of each lane is computed by the torch mirror (verified equal to the CPU reference in fp32) and bulk-loaded (``DraftTT.load_ring``);
    every later append is the DEVICE D5 with the verify rows' real taps (rows beyond ADV carry random GARBAGE, as rejected drafts do);
  * per round: block (4 ranks in lockstep, all-reduce = sum of partials) -> batched selector (per-rank top-16, host merge, batched edges) -> ONE single-core walk -> 7 proposals per lane;
  * compares with the CPU ``d`` of the same anchor: exact-equal lane-rounds (gate: at the bf16 floor, 0.886; the plan's 95 % is unreachable even in exact fp32 (0.916), see FLOOR_EQ), per-position agreement, and the AL the device proposals give on the CPU trajectory
    (a_dev = accepted prefix of the device proposals against the true continuation) next to the CPU AL (gate: within 0.05).
--fused SPEC runs the device ranks as ``DraftFused`` (dflash2f.FusedOpts.from_spec: 'v3' = the default config, 'v0' = the pre-profile round); --ref SPEC builds a SECOND rank set (e.g. v0) fed the same rings / rows
(rank sets are independent, same chip): per-layer residual + final hidden PCC of --fused vs --ref on every round (silicon numerics gate of a changed config, ke_ge3b_window.sh) and the proposals-equal fraction between them.
Prints a SUMMARY line and writes g0/ke_ge1_<label>.json. Not a timing run (non-traced stock ops are dispatch-bound; G-E2 needs the persistent-table variant + fused ops, K-E phase 2).
Exit 0 iff the gates hold (all 16 set A users = 1137 anchors: --groups "0,1,2,3;4,5,6,7;8,9,10,11;12,13,14,15" --rounds 1000)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)  # the JIT resolves relative kernel paths against the cwd first
sys.path.insert(0, str(REPO))
G0 = "/home/ttuser/ssinghal/qwen4_program/g0"
sys.path.insert(0, G0)

import eval_al as E  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--set", default="A")
ap.add_argument("--tap", default="A")
ap.add_argument("--groups", default="0,1,2,3", help="';'-separated groups of up to 4 user ids (one device pass each)")
ap.add_argument("--rounds", type=int, default=96, help="rounds per lane (the CPU trajectory's first N)")
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--cpu", action="store_true", help="dry run: the torch mirror stands in for the device")
ap.add_argument(
    "--fused",
    default="",
    help="device ranks = dflash2f.DraftFused with this FusedOpts spec ('v3' | 'v0' [,name | ,no_name | ,name=int]); '' = the stock-op DraftTT ranks",
)
ap.add_argument(
    "--tiny",
    action="store_true",
    help="plumbing check on the simulator: the tp-4 fixture of draft_sim_check, a random draft / taps / 'trajectories' (the gates are not applied; the json goes to $CLAUDE_JOB_DIR/tmp)",
)
ap.add_argument(
    "--ref",
    default="",
    help="with --fused: a reference rank set (FusedOpts spec, e.g. v0) run on the same inputs; per-layer residual / final hidden PCC + proposal agreement vs it",
)
ap.add_argument(
    "--pcc-layer", type=float, default=0.995, help="gate: min over rounds of the per-layer residual PCC (--ref)"
)
ap.add_argument("--pcc-final", type=float, default=0.998, help="gate: min over rounds of the final-hidden PCC (--ref)")
ap.add_argument(
    "--head-bf8",
    action="store_true",
    help="the lm_head table (the draft's unary scores) quantised to bfloat8_b in the layout the device matmul reads ([hidden, vocab] TILE): what a draft that shares the target's bfp8 head would see (host-only experiment, with --cpu)",
)
ap.add_argument(
    "--fp32",
    action="store_true",
    help="with --cpu: the mirror in fp32 (== eval_al fp32): the bf16 noise floor of this metric",
)
args = ap.parse_args()
B, K, TP = 4, args.k, args.tp
t0 = time.time()


def say(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


if args.tiny:
    import tempfile

    from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import synth_draft

    cfg = CFG_TP4
    raw = load_raw(synth_draft(tempfile.mkdtemp(), cfg, seed=1, base_config=str(PROGRAM / "g0/draft/config.json")))
    _g = torch.Generator().manual_seed(11)
    emb = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(cfg.vocab, cfg.hidden, generator=_g) * 0.5).to(torch.bfloat16)
    recs = {}
else:
    cfg = DraftConfig.from_json(f"{G0}/draft")
    recs = {r["user"]: r for r in json.load(open(f"{G0}/al_{args.set}_tap{args.tap}.json"))["records"]}
    emb, head = (
        t.clone() for t in E.load_target_tables()
    )  # anonymous memory: ttnn.from_torch on the mmap'd safetensors view pins file pages for minutes (window 1 hung 30 min on it)
    raw = load_raw(f"{G0}/draft")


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
                d=[int(x) for x in torch.randint(0, 900, (args.k,), generator=g)],
                t=[int(x) for x in torch.randint(0, 900, (args.k,), generator=g)],
            )
        )
        off += a + 1
    return ids, taps, dict(p0=2 * cfg.window, rounds=rounds)


if args.head_bf8:
    import ttnn as _ttnn

    _h = head.t().contiguous().reshape(1, 1, cfg.hidden, cfg.vocab).float()
    _q = _ttnn.to_torch(_ttnn.from_torch(_h, dtype=_ttnn.bfloat8_b, layout=_ttnn.TILE_LAYOUT))
    head = _q.reshape(cfg.hidden, cfg.vocab).t().contiguous().to(torch.bfloat16)
    say_ = f"lm_head quantised to bfloat8_b: max rel err {float((head.float() - _h.reshape(cfg.hidden, cfg.vocab).t()).abs().max() / _h.abs().max()):.4f} of the table max"
    print(say_, flush=True)
    del _h, _q
DT = torch.float32 if args.fp32 else torch.bfloat16
mir = DraftMirror(raw, cfg, TP, emb, head, dt=DT, ar_mode="seq", conv_exact=True, score_fp32=True)
per = cfg.vocab // TP
say("tables + draft weights loaded")

if not args.cpu:
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DraftTT, build_tables
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import Compare, run_lockstep, selector_lockstep

    dev = open_dev()
    say("device open")
    emb_t = ttnn.from_torch(
        emb.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    say("embed table uploaded")

    def make_ranks(spec):
        out = []
        for r in range(TP):
            if spec is None:
                mk, kw = DraftTT, {}
            else:
                from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts

                mk, kw = DraftFused, dict(opts=FusedOpts.from_spec(spec))
            out.append(
                mk(
                    dev,
                    shard_weights(raw, cfg, TP, r),
                    cfg,
                    lanes=B,
                    embed=emb_t,
                    lm_head_shard=head[r * per : (r + 1) * per],
                    **kw,
                )
            )
            say(f"rank {r} ({spec or 'stock DraftTT'}) uploaded")
        return out

    assert not args.ref or args.fused, "--ref needs --fused"
    ranks = make_ranks(args.fused or None)
    refs = make_ranks(args.ref) if args.ref else []
    say("device ranks up", ranks[0].o if args.fused else "")
    cmp = Compare(ranks, refs) if refs else None
    ref_eq = []

res, rng = [], torch.Generator().manual_seed(11)
for g, grp in enumerate(args.groups.split(";")):
    users = [int(u) for u in grp.split(",")]
    lanes = (users + [users[-1]] * B)[:B]
    live = len(users)
    data = []
    for u in lanes:
        data.append(user_data(u))
    p0 = [d[2]["p0"] for d in data]
    mir.new_rings(B)
    for lane, (ids, taps, rec) in enumerate(data):  # warm window: the (verified) mirror pipeline
        m = min(p0[lane], cfg.window)
        mir.fill(taps[:, p0[lane] - m : p0[lane]], p0[lane], lane)
    if not args.cpu:
        for rs in (ranks, refs):
            for r, rk in enumerate(rs):
                rk.load_ring(mir.rings[r])
    say(f"group {g} users {users}: rings warm at p0={p0}")
    p = list(p0)
    nr = [
        min(args.rounds, len(data[l][2]["rounds"])) if l < live else 0 for l in range(B)
    ]  # lanes finish at different rounds
    n_rounds = max(nr)
    for rnd in range(n_rounds):
        act = [l for l in range(B) if rnd < nr[l]]
        anchors = [int(data[l][0][p[l]]) for l in range(B)]
        assert all(p[l] == p0[l] + data[l][2]["rounds"][rnd]["off"] for l in act), "trajectory drifted from the CPU one"
        if args.cpu:
            props = mir.propose(mir.block(anchors, p), anchors, K)
        else:
            T = build_tables(cfg, B, p, p, ranks[0].s.q_heads)
            blk = torch.full((B, LANE_ROWS), cfg.mask_id, dtype=torch.long)
            blk[:, 0] = torch.tensor(anchors)
            if cmp:
                hid, hid_r = cmp.block(blk.reshape(-1), T)
            else:
                hid = run_lockstep(ranks, blk.reshape(-1), T)
            props = selector_lockstep(ranks, hid, anchors, K)
            if cmp:
                props_r = selector_lockstep(refs, hid_r, anchors, K)
                ref_eq.append([[int(x) for x in props[l]] == [int(x) for x in props_r[l]] for l in act])
        for l in act:
            c = data[l][2]["rounds"][rnd]
            mine = [int(x) for x in props[l]]
            res.append(
                dict(
                    group=g,
                    rnd=rnd,
                    user=lanes[l],
                    eq=mine == c["d"][:K],
                    pos_eq=[a == b for a, b in zip(mine, c["d"])],
                    a_dev=E.accept_len(mine, [int(x) for x in c["t"][:K]]),
                    a_cpu=c["a"],
                )
            )
        adv = [
            data[l][2]["rounds"][rnd]["a"] + 1 if l in act else 0 for l in range(B)
        ]  # accepted rows + the bonus; a finished / dead lane idles (p fixed, all 8 rows garbage)
        rows = torch.zeros(cfg.ntaps, B * LANE_ROWS, cfg.hidden, dtype=DT)
        for l in range(B):
            for j in range(LANE_ROWS):
                rows[:, j * B + l] = (
                    data[l][1][:, p[l] + j]
                    if j < adv[l]
                    else (torch.randn(cfg.ntaps, cfg.hidden, generator=rng) * 9).to(DT)  # rejected rows = garbage
                )
        if args.cpu:
            mir.append_all(rows, p, adv)
        else:
            T = build_tables(cfg, B, p, p, ranks[0].s.q_heads)
            cat = rows.permute(1, 0, 2).reshape(1, 1, B * LANE_ROWS, -1)
            for rk in ranks + refs:
                rk.append(rk.up(cat), T)
        p = [p[l] + adv[l] for l in range(B)]
        if rnd % 8 == 0 or rnd == n_rounds - 1:
            e = np.mean([r["eq"] for r in res if r["group"] == g and r["rnd"] == rnd])
            say(f"group {g} round {rnd}: proposals equal on {e:.2f} of the live lanes; p={p}")
if not args.cpu:
    close_dev(dev)

eq = float(np.mean([r["eq"] for r in res]))
pos = np.mean([r["pos_eq"] for r in res], 0).round(3).tolist()
al_dev, al_cpu = float(np.mean([r["a_dev"] + 1 for r in res])), float(np.mean([r["a_cpu"] + 1 for r in res]))
# The plan's 95 % cannot be met by ANY implementation: the exact fp32 math (== eval_al --fp32) agrees with the bf16 CPU records on only FLOOR_EQ of the lane-rounds
# (cpu_dry_all16_fp32, set A tap A, all 16 users, 1137 lane-rounds: 0.916, AL 3.536; the bf16 mirror, i.e. the device algebra, 0.913, AL 3.531; CPU records AL 3.547).
# Gate = at the floor (floor - 0.03) AND the AL within 0.05.
FLOOR_EQ, SLACK = 0.916, 0.03
ok = args.tiny or (eq >= FLOOR_EQ - SLACK and abs(al_dev - al_cpu) <= 0.05)
num = {}
if not args.cpu and refs:  # the silicon numerics gate of a changed config vs the reference config, same inputs
    num = cmp.summary(args.pcc_layer, args.pcc_final)
    num.update(ref=args.ref, proposals_equal_vs_ref=float(np.mean([e for row in ref_eq for e in row])))
    ok = ok and (
        num["ok"] or args.tiny and min(num["layer_pcc_min"]) >= 0.99
    )  # (the tiny fixture: the PCC floors of the real run do not apply, 0.99 does)
out = dict(
    label=args.label,
    cpu_dry_run=args.cpu,
    fp32=args.fp32,
    groups=args.groups,
    lane_rounds=len(res),
    equal_frac=eq,
    floor_eq=FLOOR_EQ,
    pos_agree=pos,
    al_device_on_cpu_trajectory=al_dev,
    al_cpu=al_cpu,
    fused=args.fused,
    numerics_vs_ref=num,
    gate_ok=ok,
    seconds=round(time.time() - t0),
)
json.dump(
    out,
    open(
        f"{os.environ.get('CLAUDE_JOB_DIR', '/tmp')}/tmp/ke_ge1_tiny.json"
        if args.tiny
        else f"{G0}/ke_ge1_{args.label}.json",
        "w",
    ),
)
print(
    f"SUMMARY ke_ge1 {args.label} cpu_dry_run={int(args.cpu)} lane_rounds={len(res)} proposals_equal={eq:.3f} (gate >= {FLOOR_EQ - SLACK:.3f}; fp32 floor {FLOOR_EQ}; plan 0.95 unreachable) "
    f"AL device {al_dev:.3f} vs CPU {al_cpu:.3f} (gate |d| <= 0.05) pos_agree={pos} {'PASS' if ok else 'FAIL'}"
)
if num:
    print(
        f"NUMERICS {args.fused} vs {args.ref}: per-layer PCC min {[round(x, 5) for x in num['layer_pcc_min']]} (gate >= {args.pcc_layer}) final PCC min {num['final_pcc_min']:.5f} mean {num['final_pcc_mean']:.5f} (gate >= {args.pcc_final}) "
        f"proposals equal to the ref's {num['proposals_equal_vs_ref']:.3f} {'PASS' if num['ok'] else 'FAIL'}"
    )
sys.exit(0 if ok else 1)

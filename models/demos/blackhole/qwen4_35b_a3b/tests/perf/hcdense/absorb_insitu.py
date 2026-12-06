# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC in-situ gate (ABSORB; ``--lever QWEN4_AR_PACK --live-only`` for PACK): ONE chip slice of the real 40-layer model, the lever off vs on, in ONE session.

For every live-user count B (``QWEN4_B``; 32 = default) and every flag value the slice model is built eager (once) and traced
(``--repeat`` times, flags interleaved so a drift of the box shows up between repeats), run for ``--steps`` steps on the same
random tokens, and the per-step ``(tokens, candidate rows)`` are compared BIT for BIT (torch.equal): flag on == flag off, eager ==
traced, for the live rows and for all 32 rows.  The traced runs also give the replay-only step time (the merge-gate number: the
gain of the flag in situ).  One JSON line per run + one verdict per B; ``sha`` is the hash of the flag-off outputs so a later run on
another commit can prove that plain tokens did not move.

    chips.sh run b2-hcdense -- timeout -s TERM 1500 python absorb_insitu.py --b 4,8,32 --steps 12 --repeat 2 --out X.jsonl
Lone smoke: ``--layers 4 --steps 6 --b 32 --repeat 1`` (a QSA layer and a GDN layer, 1 traced run per flag)."""

import argparse
import gc
import hashlib
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
# Program-count budget (B6-FUSION D-81): programs removed per step by the lever and the stock floor per program.  ABSORB: 78 of the 80 HC writes
# (the write before the PLE step and the one before the head stay).  PACK removes none (pack_copy / the packing writer REPLACE an existing copy / writer):
# a payload lever, its saving is the all-reduce time on the ring, which this single-chip session does not have.
PROGRAMS_REMOVED = {
    "QWEN4_HC_ABSORB": 78,
    "QWEN4_AR_PACK": 0,
    "QWEN4_HC_GATE_ROWS": 0,
}  # GATE_ROWS removes no program: its saving is kernel time, ``--expected-us``
FLOOR_US = 5.3  # the old per-program estimate, kept in the output as product_us
# D-85 gate: expected saved_us = kernel us of the removed programs + GAP_US x programs_removed - kernel us added to the surviving programs; merge when the measured
# saved_us >= 50 % of it.  ABSORB removes the HC writes: 511 us / 80 programs on the silicon census = 6.39 us of kernel each.
KERNEL_US_REMOVED = {"QWEN4_HC_ABSORB": 6.39, "QWEN4_AR_PACK": 0.0, "QWEN4_HC_GATE_ROWS": 0.0}
GAP_US = 1.5


def l1_canary_replays(mesh, m, pos, nbytes=6144):
    """Audit M2 (R in L1 is a per-stage L1 temporary whose address is baked into the trace; after the capture its range is free for the allocator): allocate a persistent
    L1 canary (one ``nbytes`` page on every L1 bank = the size of one R) AFTER the last capture, fill it, replay the captured traces, and compare it.  The canary is
    declared corruptible to the trace-allocation tracker (``TT_METAL_TRACE_ALLOC_TRACKING=1`` raises at ``execute_trace`` for any other buffer allocated after a capture that is
    still alive at a replay = the real guard).  Returns the diagnosis: ``intact`` False means the replays write into the range the allocator hands out after a capture.
    """
    grid = mesh.compute_with_storage_grid_size()
    nb = grid.x * grid.y
    pat = (torch.arange(nb * nbytes // 2) % 97 + 1).float().reshape(1, 1, nb, nbytes // 2).bfloat16()
    low0 = mesh.lowest_occupied_compute_l1_address()
    can = ttnn.from_torch(
        pat, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    low1 = mesh.lowest_occupied_compute_l1_address()
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker

    TraceAllocationTracker.acknowledge_corruptible(can)  # no-op unless tracking is on
    m.replay_only_us(pos - 1)
    bad = ttnn.to_torch(can).reshape(1, 1, nb, nbytes // 2) != pat
    cols = bad.any(dim=(0, 1, 2)).nonzero().flatten()
    out = dict(
        banks=nb,
        bytes_per_bank=nbytes,
        lowest_before=low0,
        lowest_after=low1,
        intact=bool(not bad.any()),
        bad_banks=int(bad.any(dim=3).sum()),
        bad_bytes_lo=int(cols.min()) * 2 if len(cols) else None,
        bad_bytes_hi=int(cols.max()) * 2 + 1 if len(cols) else None,
    )
    ttnn.deallocate(can)
    return out


def run_one(mesh, root, chip, layers, steps, seed, traced, canary=False, spread=False):
    """Build the slice model under the current env, run ``steps`` steps; returns (outs [(tokens, cand)], live, replay-only dict|None)."""
    m = M.Qwen4Model(
        mesh,
        CFG,
        root,
        chip=chip,
        layer_ids=list(range(layers)),
        options=M.ModelOptions(split_trace=True, warm_calls=1, use_trace=traced),
    )
    hc0 = getattr(m.layers[0], "hc", {}).get("attn")
    live, absorb = m.opts.live, (m.opts.hc_absorb, m.opts.pack_users(), getattr(hc0, "gate_rows", None))
    toks = torch.randint(0, CFG.vocab_size, (32, 40), generator=torch.Generator().manual_seed(seed))
    toks[live:] = 0  # B < 32: the dead lanes feed token 0
    m.reset_state()
    outs, pos, rep = [], 0, None

    def step():
        nonlocal pos
        r = m.step(toks[:, pos], pos)
        outs.append((r.tokens.clone(), ttnn.to_torch(m._cand).float().reshape(32, -1).clone()))
        pos += 1

    while pos < steps:
        step()
    if traced:
        while True:  # the variants of the last position are captured on their second visit
            try:
                rep = m.replay_only_us(pos - 1)
                break
            except KeyError:
                if pos >= 40:
                    raise
                step()
        if canary:
            rep["canary"] = l1_canary_replays(mesh, m, pos)
    build_s = round(m.build_s, 1)
    if (
        spread and not traced
    ):  # the router ids of the last step per layer: active experts per device range over all 32 rows vs the live rows (the dead rows route too)
        try:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import ExpertLog

            log = ExpertLog(m.parts, [(64 * d, 64 * d + 64) for d in range(4)], live)
            for idx, layer in zip(m.layer_ids, m.layers):
                log.record(idx, layer)
            sm = log.summary()
            spread = {k: v for k, v in sm.items() if k.startswith("mean_") or k == "live_rows"}
        except Exception as e:  # noqa: BLE001  (no fused MoE front in this config)
            spread = dict(err=str(e)[:120])
    m.close()
    del m
    gc.collect()
    return outs, live, absorb, rep, build_s, (spread or None)


def same(x, y, live, n):
    """Bit equality of the first n steps: (live rows, all rows)."""
    eq_live = eq_all = True
    for (tx, cx), (ty, cy) in zip(x[:n], y[:n]):
        eq_all &= torch.equal(tx, ty) and torch.equal(cx, cy)
        eq_live &= torch.equal(tx[:live], ty[:live]) and torch.equal(cx[:live], cy[:live])
    return dict(live=bool(eq_live), all=bool(eq_all))


def sha(outs, n):
    h = hashlib.sha1()
    for t, c in outs[:n]:
        h.update(t.numpy().tobytes())
        h.update(c.numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--slice", type=int, default=0)
    ap.add_argument("--layers", type=int, default=CFG.num_hidden_layers)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b", default="4,8,32", help="live-user counts (QWEN4_B); 32 = default")
    ap.add_argument("--lever", default="QWEN4_HC_ABSORB", help="the env flag toggled (0 / 1)")
    ap.add_argument(
        "--base-env",
        default="{}",
        help='JSON env applied to BOTH configs, e.g. {"QWEN4_HC_ABSORB": "1"} for PACK on top of ABSORB',
    )
    ap.add_argument(
        "--live-only",
        action="store_true",
        help="the verdict needs the live rows only (PACK: the dead rows are zero instead of junk)",
    )
    ap.add_argument(
        "--eager-only",
        action="store_true",
        help="no trace runs (the ttsim simulator has slow dispatch only): off == on eager, no replay gain",
    )
    ap.add_argument(
        "--save-pt", default=None, help="dir: save the eager runs' (tokens, candidate rows) per B and flag as .pt"
    )
    ap.add_argument(
        "--compare-pt",
        default=None,
        help="dir of a --save-pt run (the sim): the eager runs must equal the saved ones bit for bit",
    )
    ap.add_argument(
        "--added-us",
        type=float,
        default=0.0,
        help="kernel us ADDED to the surviving programs per step (ABSORB measured +6.0 us per absorbed read with R in DRAM, "
        "+0.7 with R in L1: prof_fused_read.py --absorb), subtracted in expected_us",
    )
    ap.add_argument(
        "--expected-us",
        default=None,
        help="comma list aligned with --b: the D-85 expected_us of the lever per B (overrides the programs-removed formula; QWEN4_HC_GATE_ROWS: 80 reads x saved us = 232,200,128,0 at B=4,8,16,32)",
    )
    ap.add_argument(
        "--expert-spread",
        action="store_true",
        help="record the active routed experts per device range (all rows vs live rows) of the last step per layer (the dead rows route too: does the flag change the expert union?)",
    )
    ap.add_argument(
        "--l1-canary",
        action="store_true",
        help="audit M2: after the last capture of every traced run allocate an L1 canary, replay, compare (run with TT_METAL_TRACE_ALLOC_TRACKING=1)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base_env = json.loads(a.base_env)
    fo = open(a.out, "a") if a.out else None

    def emit(**r):
        s = json.dumps(r, default=str)
        print(s, flush=True)
        if fo:
            fo.write(s + "\n")
            fo.flush()

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
    ok = True
    try:
        for bi, b in enumerate([int(x) for x in a.b.split(",")]):
            res, us = {}, {"0": [], "1": []}
            plan = [("eager", "0"), ("eager", "1")]
            if not a.eager_only:
                plan += [("traced", f) for _ in range(a.repeat) for f in ("0", "1")]
            for mode, flag in plan:
                env = dict(base_env, **{a.lever: flag})
                if b != 32:
                    env["QWEN4_B"] = str(b)
                saved = {
                    k: os.environ.get(k) for k in {"QWEN4_HC_ABSORB", "QWEN4_AR_PACK", "QWEN4_B", a.lever, *base_env}
                }
                for k in saved:
                    os.environ.pop(k, None)
                os.environ.update(env)
                t0 = time.time()
                try:
                    outs, live, absorb, rep, build_s, spread = run_one(
                        mesh, a.root, a.slice, a.layers, a.steps, a.seed, mode == "traced", a.l1_canary, a.expert_spread
                    )
                finally:
                    for k, v in saved.items():
                        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                res.setdefault((mode, flag), outs)
                if mode == "eager" and (a.save_pt or a.compare_pt):
                    pt = {f"s{i}_{k}": v for i, (t, c) in enumerate(outs) for k, v in (("tokens", t), ("cand", c))}
                    f = os.path.join(a.save_pt or a.compare_pt, f"insitu_L{a.layers}_B{b}_n{a.steps}_flag{flag}.pt")
                    if a.save_pt:
                        os.makedirs(a.save_pt, exist_ok=True)
                        torch.save(pt, f)
                    if a.compare_pt:
                        ref = torch.load(f)
                        emit(ev="vs_saved", B=b, flag=flag, equal=all(torch.equal(v, ref[k]) for k, v in pt.items()))
                if rep:
                    us[flag].append(rep["median_us"])
                emit(
                    ev="run",
                    B=b,
                    live=live,
                    lever=a.lever,
                    flag=flag,
                    active=dict(absorb=absorb[0], pack_users=absorb[1], gate_rows=absorb[2]),
                    mode=mode,
                    slice=a.slice,
                    layers=a.layers,
                    steps=a.steps,
                    secs=round(time.time() - t0, 1),
                    build_s=build_s,
                    replay=rep,
                    expert_spread=spread,
                    sha=sha(outs, a.steps),
                )
            n = a.steps
            v = dict(off_vs_on_eager=same(res[("eager", "0")], res[("eager", "1")], live, n))
            if not a.eager_only:
                v.update(
                    off_vs_on_traced=same(res[("traced", "0")], res[("traced", "1")], live, n),
                    eager_vs_traced_off=same(res[("eager", "0")], res[("traced", "0")], live, n),
                    eager_vs_traced_on=same(res[("eager", "1")], res[("traced", "1")], live, n),
                )
            v["finite"] = all(bool(torch.isfinite(c).all()) for o in res.values() for _, c in o)
            good = (
                all(x["live"] and (x["all"] or a.live_only) for x in v.values() if isinstance(x, dict)) and v["finite"]
            )
            ok &= good
            emit(ev="verdict", B=b, ok=good, sha_off=sha(res[("eager" if a.eager_only else "traced", "0")], n), **v)
            if a.eager_only:
                continue
            saved = statistics.median(us["0"]) - statistics.median(us["1"])
            removed = PROGRAMS_REMOVED.get(a.lever, 0)
            expected = removed * (KERNEL_US_REMOVED.get(a.lever, 0.0) + GAP_US) - a.added_us
            if a.expected_us:
                expected = float(a.expected_us.split(",")[bi])
            emit(
                ev="gain",
                B=b,
                replay_us_off=us["0"],
                replay_us_on=us["1"],
                saved_us=round(saved, 1),
                programs_removed=removed,
                product_us=round(removed * FLOOR_US, 1),
                ratio=round(saved / (removed * FLOOR_US), 2) if removed else None,  # the old D-81 ratio
                expected_us=round(expected, 1),
                ratio_expected=round(saved / expected, 2)
                if expected > 0
                else None,  # D-85 merge gate: >= 0.5, or explained
            )
    finally:
        ttnn.close_mesh_device(mesh)
    emit(ev="done", ok=ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

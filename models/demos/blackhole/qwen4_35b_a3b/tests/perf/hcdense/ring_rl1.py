# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC R-in-L1, RING RUNG 0: the 40-layer model on the real 1x4 ring, ABSORB off vs ABSORB + ``QWEN4_HC_R_L1=1`` (R' in L1, in place), in ONE session.

Per live-user count B (``--b 4,32``) and config (off = ``QWEN4_HC_ABSORB=0``; on = ``QWEN4_HC_ABSORB=1``, R' in L1 because this script sets ``QWEN4_HC_R_L1=1`` before the
model modules are imported; ``QWEN4_HC_R_L1=0`` in the caller's env makes "on" the ABSORB-with-R-in-DRAM control) the model is built on the mesh (``mesh_slices`` per-device weights,
``RingHooks``: ttnn.all_reduce / all_gather inside the step) and run eager (once) and traced (``--repeat`` times, configs interleaved: box drift shows between repeats):

  L1 gate     lowest occupied compute L1 address of the (lockstep) mesh allocator sampled after the build, before + after EVERY all_reduce, at EVERY gdn_step launch (R alive, partial
              alive) and after every step; the worst sample must leave ``lowest - cb_end >= --need`` (cb_end 866240 = the GDN step static CB end, L1-aux GDN; need 8192).  The host
              CB-vs-L1-buffer validator inside every program launch (incl. the CCL programs) is the exact guard for what the samples cannot see (the reduce_scatter / all_gather
              temporaries live INSIDE the call): a clash is a TT_THROW with both numbers (ev EXC).
  bit-equal   per step (tokens, final hidden, candidate rows): off == on (eager, traced), eager == traced (off, on); the live rows are the gate, all 32 rows are reported.
  replay-only the traced runs' replay-only step time (profiler off, tracking off: ``model.replay_only_us``), alternating off / on; ``gain`` = saved us vs ``expected_us`` (D-85).
  canary      after the last capture of every traced run: one 6144 B/bank L1 buffer (the size of one R') per device, replays, compare (``--tracker`` process: run with
              ``TT_METAL_TRACE_ALLOC_TRACKING=1``, the unsafe-buffer counts per config are reported, replays are NOT stopped): the clobber is the pre-existing post-capture hazard
              (every L1 transient of a trace is free after the capture); the gate is off == on.

    chips.sh run b2-hcdense -- timeout -s TERM 900 python ring_rl1.py --out X.jsonl                     (main: B 4,32, ~12 min of ring)
    chips.sh run b2-hcdense -- env TT_METAL_TRACE_ALLOC_TRACKING=1 timeout -s TERM 330 python ring_rl1.py --tracker --b 4 --repeat 1 --budget-s 240 --out Y.jsonl    (~4 min)
    ``ring_rl1.sh <task>`` runs both + a canary after each (<= 20 min of ring).
One-chip smoke (sim or a chip): ``--chips 0 --ring-devices 4 --layer-ids 0,3 --steps 3 --b 4 --eager-only --repeat 1`` (identity hooks, slice 0 of 4)."""

import argparse
import gc
import hashlib
import json
import os
import re
import signal
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[7]
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
GDN_CB_END = (
    866240  # static CB end of the L1-aux GDN step (112576 + 753664); QWEN4_GDN_DEPTH_IN_ITEMS=1 lowers it to 735168
)
NEED = 8192  # one R' (6144 B/bank) + 2048 B margin
# D-85: programs removed per step by ABSORB (78 of 80 HC writes) x (kernel us + gap us) - kernel us added to the surviving reads (R in L1: 78 x 2.0)
PROGRAMS_REMOVED, KERNEL_US_REMOVED, GAP_US, ADDED_US_L1 = 78, 6.39, 1.5, 156.0
CANARY_BYTES = 6144


# ------------------------------------------------------------------------------------------------ pure helpers (host-tested)
class L1Sampler:
    """The lowest live L1 address (``low()``) at labelled points; keeps the minimum, where it was, and the counts per kind."""

    def __init__(self, low):
        self.low, self.n, self.min, self.at = low, {}, None, None

    def note(self, kind: str, where=None):
        v = self.low()
        self.n[kind] = self.n.get(kind, 0) + 1
        if v is not None and (self.min is None or v < self.min):
            self.min, self.at = v, (kind, where)
        return v

    def report(self, cb_end: int = GDN_CB_END, need: int = NEED) -> dict:
        margin = None if self.min is None else self.min - cb_end
        return dict(
            min_lowest=self.min,
            at=self.at,
            counts=dict(self.n),
            cb_end=cb_end,
            margin=margin,
            need=need,
            ok=margin is not None and margin >= need,
        )


def make_hooks(inner, sampler: L1Sampler):
    """``inner`` (RingHooks or identity Hooks) with the lowest-L1 sampled before and after every all_reduce."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

    class SampleHooks(M.Hooks):
        def allreduce(self, partial, seam):
            where = (seam.layer, seam.block)
            sampler.note("ar_pre", where)
            out = inner.allreduce(partial, seam)
            sampler.note("ar_post", where)
            return out

        def candidate_gather(self, candidates, seam):
            return inner.candidate_gather(candidates, seam)

    return SampleHooks()


def same(x, y, live: int, n: int) -> dict:
    """Bit equality of the first n steps of two runs of (tokens, hidden, cand): live rows / all rows."""
    eq_live = eq_all = True
    for sx, sy in zip(x[:n], y[:n]):
        eq_all &= all(torch.equal(p, q) for p, q in zip(sx, sy))
        eq_live &= all(torch.equal(p[:live], q[:live]) for p, q in zip(sx, sy))
    return dict(live=bool(eq_live), all=bool(eq_all), steps=min(n, len(x), len(y)))


def sha(outs, n: int) -> str:
    h = hashlib.sha1()
    for step in outs[:n]:
        for t in step:
            h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def plan(bs, repeat: int, eager_only: bool = False):
    """Run order: round 0 = per B: eager off, eager on, traced off, traced on; rounds 1.. = per B: traced off, traced on.  The key A/B of every B is complete after round 0,
    so a budget stop still leaves one sample per flag and B."""
    out = []
    for r in range(1 if eager_only else max(1, repeat)):
        for b in bs:
            if r == 0:
                out += [(b, "eager", "off"), (b, "eager", "on")]
            if not eager_only:
                out += [(b, "traced", "off"), (b, "traced", "on")]
    return out


def gain(off_us, on_us, added_us: float = ADDED_US_L1) -> dict:
    saved = statistics.median(off_us) - statistics.median(on_us)
    expected = PROGRAMS_REMOVED * (KERNEL_US_REMOVED + GAP_US) - added_us
    return dict(
        replay_us_off=off_us,
        replay_us_on=on_us,
        saved_us=round(saved, 1),
        programs_removed=PROGRAMS_REMOVED,
        expected_us=round(expected, 1),
        ratio_expected=round(saved / expected, 2) if expected > 0 else None,  # D-85 gate >= 0.5
    )


def canary_pattern(banks: int, nbytes: int = CANARY_BYTES) -> torch.Tensor:
    return (torch.arange(banks * nbytes // 2) % 97 + 1).float().reshape(1, 1, banks, nbytes // 2).bfloat16()


def canary_bad(copies, pat: torch.Tensor) -> dict:
    """``copies`` = the canary as read back from every device; the diagnosis (bad banks / byte range) per device and in total."""
    per = []
    for c in copies:
        bad = c.reshape(pat.shape) != pat
        cols = bad.any(dim=(0, 1, 2)).nonzero().flatten()
        per.append(
            dict(
                bad_banks=int(bad.any(dim=3).sum()),
                bytes_lo=int(cols.min()) * 2 if len(cols) else None,
                bytes_hi=int(cols.max()) * 2 + 1 if len(cols) else None,
            )
        )
    return dict(intact=all(p["bad_banks"] == 0 for p in per), devices=per)


def clash(err: str) -> dict:
    m = re.search(r"L1 buffer allocated at (\d+) and static circular buffer region ends at (\d+)", err)
    return dict(clash=bool(m), l1_buffer=m and int(m[1]), cb_end=m and int(m[2]))


# ------------------------------------------------------------------------------------------------ device parts
def l1_canary(mesh, m, pos: int, nbytes: int = CANARY_BYTES) -> dict:
    """After the last capture: allocate one ``nbytes`` page on every L1 bank of every device, fill, replay the captured traces, compare per device."""
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker

    import ttnn

    grid = mesh.compute_with_storage_grid_size()
    banks = grid.x * grid.y
    pat = canary_pattern(banks, nbytes)
    low0 = mesh.lowest_occupied_compute_l1_address()
    can = ttnn.from_torch(
        pat,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    low1 = mesh.lowest_occupied_compute_l1_address()
    TraceAllocationTracker.acknowledge_corruptible(can)  # no-op unless tracking is on
    m.replay_only_us(pos - 1, reps=2)
    out = canary_bad([ttnn.to_torch(t) for t in ttnn.get_device_tensors(can)], pat)
    out.update(banks=banks, bytes_per_bank=nbytes, lowest_before=low0, lowest_after=low1)
    ttnn.deallocate(can)
    return out


class Tracker:
    """Report-only trace-allocation tracking (process started with TT_METAL_TRACE_ALLOC_TRACKING=1): count the unsafe buffers per config at every replay instead of raising."""

    def __init__(self):
        from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker as T

        self.cur, self.log, self.T = None, {}, T
        orig = T.verify_before_replay.__func__

        def patched(cls, mesh_device, trace_id):
            e = self.log.setdefault(self.cur, dict(replays=0, flagged=0, max_buffers=0, ops={}))
            e["replays"] += 1
            try:
                orig(cls, mesh_device, trace_id)
            except RuntimeError as ex:
                msg = str(ex)
                e["flagged"] += 1
                mm = re.search(r"Found (\d+) device", msg)
                e["max_buffers"] = max(e["max_buffers"], int(mm[1]) if mm else 0)
                if e["flagged"] == 1:
                    for op in re.findall(r"\[op: ([^\]]+)\]", msg):
                        e["ops"][op] = e["ops"].get(op, 0) + 1

        T.verify_before_replay = classmethod(patched)


def run_one(mesh, a, chips, layer_ids, tokens, b, mode, cfg, rec, tracker=None):
    """Build the model on the mesh under the env of (b, cfg), run it; returns dict(outs, live, rep, l1, canary, build_s)."""
    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.ringlite import run_ringlite as rr
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    traced = mode == "traced"
    keys = ("QWEN4_HC_ABSORB", "QWEN4_B")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ["QWEN4_HC_ABSORB"] = "1" if cfg == "on" else "0"
    os.environ.pop("QWEN4_B", None)
    if b != 32:
        os.environ["QWEN4_B"] = str(b)
    sampler = L1Sampler(mesh.lowest_occupied_compute_l1_address)
    ring = len(chips) > 1
    topo = ttnn.Topology.Ring if a.fabric == "ring" else ttnn.Topology.Linear
    rmc = ttnn.DRAM_MEMORY_CONFIG if a.reduce_out == "dram" else None
    inner = M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=rmc) if ring else M.Hooks()
    ms = msl.MeshSlices(mesh, chips)
    ms.install()
    gs = gs0 = None
    try:
        try:
            m = M.Qwen4Model(
                mesh, CFG, a.root, chip=chips[0], layer_ids=layer_ids,
                layer_factory=msl.layer_factory(ms, mbd.default_layer_factory),
                parts_factory=msl.parts_factory(ms, mbd.default_parts_factory),
                hooks=make_hooks(inner, sampler),
                options=M.ModelOptions(split_trace=not a.fused_trace, use_trace=traced, ring_devices=a.ring_devices or len(chips), warm_calls=1, share_qsa_inputs=True),
                log=lambda s: None,
            )  # fmt: skip
        finally:
            ms.uninstall()
        live, absorb = m.opts.live, m.opts.hc_absorb
        sampler.note("built")
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import (
            gdn_step as gs,  # after the build: the p3 preset is selected by the model
        )

        gs0 = gs.run

        def run_logged(*args, **kw):  # the live lowest L1 at every GDN step launch (R' alive, partial alive)
            sampler.note("gdn_launch")
            return gs0(*args, **kw)

        gs.run = run_logged
        taps = rr.Taps(m, mesh, per_layer=False, tap_dram=True)
        toks = tokens.clone()
        toks[live:] = 0  # B < 32: the dead lanes feed token 0
        m.reset_state()
        outs, pos, rep, can = [], 0, None, None
        if tracker:
            tracker.cur = f"{cfg}"

        def step():
            nonlocal pos
            r = m.step(toks[:, pos], pos)
            sampler.note("step", pos)
            outs.append((r.tokens.clone(), taps.hidden().clone(), rr.dev0(m._cand).float().reshape(32, -1).clone()))
            pos += 1

        while pos < a.steps:
            step()
        if traced:
            while True:  # the variants of the last position are captured on their second visit
                try:
                    rep = m.replay_only_us(pos - 1, reps=a.replay_reps)
                    break
                except KeyError:
                    if pos >= 40:
                        raise
                    step()
            can = l1_canary(mesh, m, pos) if a.canary else None
        l1 = sampler.report(a.cb_end, a.need)
        build_s = round(m.build_s, 1)
        stats = dict(m.stats)
        same_dev = taps.same_on_devices
        m.close()
        del m, taps
        return dict(
            outs=outs,
            live=live,
            absorb=absorb,
            rep=rep,
            l1=l1,
            canary=can,
            build_s=build_s,
            stats=stats,
            same_on_devices=same_dev,
        )
    finally:
        if gs is not None and gs0 is not None:
            gs.run = gs0
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        msl.MeshSlices.reset_programs()
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--chips", default="0,1,2,3", help="converter slices, one per mesh device (1x4 ring = 0,1,2,3)")
    ap.add_argument("--layer-ids", default="all", help="comma list of backbone layers or 'all' (0..39)")
    ap.add_argument("--b", default="4,32", help="live-user counts (QWEN4_B)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=2, help="traced runs per config and B (interleaved off / on)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-reps", type=int, default=20)
    ap.add_argument("--eager-only", action="store_true", help="no trace (the ttsim simulator has slow dispatch only)")
    ap.add_argument("--no-canary", dest="canary", action="store_false")
    ap.add_argument(
        "--tracker",
        action="store_true",
        help="process started with TT_METAL_TRACE_ALLOC_TRACKING=1: report-only unsafe-buffer counts per config",
    )
    ap.add_argument(
        "--cb-end",
        type=int,
        default=GDN_CB_END,
        help="static CB end the L1 samples are held against (866240; 735168 with QWEN4_GDN_DEPTH_IN_ITEMS=1)",
    )
    ap.add_argument("--need", type=int, default=NEED)
    ap.add_argument(
        "--budget-s",
        type=float,
        default=840.0,
        help="no run is started that would not finish inside this many seconds from the start",
    )
    ap.add_argument("--fabric", default="ring", choices=["1d", "ring"])
    ap.add_argument("--reduce-out", default="dram", choices=["dram", "input"])
    ap.add_argument(
        "--ring-devices",
        type=int,
        default=0,
        help="ModelOptions.ring_devices (default: number of chips; 4 for the one-chip smoke)",
    )
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--l1-small", type=int, default=4096, help="l1_small_size (CCL semaphores in L1_SMALL, not mid-L1)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    os.environ.setdefault(
        "QWEN4_HC_R_L1", "1"
    )  # model_build.R_MEM is read at import: before the model modules below (QWEN4_HC_R_L1=0 in the caller's env = the R-in-DRAM control)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    fo = open(a.out, "a") if a.out else None

    def emit(**r):
        s = json.dumps(r, default=str)
        print(s, flush=True)
        if fo:
            fo.write(s + "\n")
            fo.flush()

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    chips = [int(c) for c in a.chips.split(",")]
    layer_ids = list(range(CFG.num_hidden_layers)) if a.layer_ids == "all" else [int(x) for x in a.layer_ids.split(",")]
    bs = [int(x) for x in a.b.split(",")]
    tokens = torch.randint(0, CFG.vocab_size, (32, 256), generator=torch.Generator().manual_seed(a.seed))[
        :, : max(a.steps, 40)
    ]
    tracker = Tracker() if a.tracker else None
    t_start = time.time()
    emit(
        ev="args",
        **vars(a),
        r_l1=os.environ.get("QWEN4_HC_R_L1"),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        tracking=os.environ.get("TT_METAL_TRACE_ALLOC_TRACKING"),
    )
    if len(chips) > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if a.fabric == "ring" else ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, len(chips)), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small
    )
    rc, res, us, lives, took = 0, {}, {}, {}, {}
    try:
        emit(
            ev="mesh",
            shape=list(mesh.shape),
            ids=list(mesh.get_device_ids()),
            chips=chips,
            layer_ids=len(layer_ids),
            lowest_empty=mesh.lowest_occupied_compute_l1_address(),
        )
        for b, mode, cfg in plan(bs, a.repeat, a.eager_only):
            est = max(took.get(mode, [90.0]))
            if time.time() - t_start + est > a.budget_s:
                emit(ev="STOP", reason="budget", elapsed_s=round(time.time() - t_start), next=[b, mode, cfg], est_s=est)
                break
            t0 = time.time()
            try:
                r = run_one(mesh, a, chips, layer_ids, tokens, b, mode, cfg, emit, tracker)
            except Exception as e:  # noqa: BLE001
                emit(
                    ev="EXC",
                    B=b,
                    mode=mode,
                    cfg=cfg,
                    error=str(e).strip().splitlines()[0][:300] if str(e).strip() else repr(e),
                    **clash(str(e)),
                )
                rc = 3
                break
            took.setdefault(mode, []).append(time.time() - t0)
            res.setdefault((b, mode, cfg), r["outs"])
            lives[b] = r["live"]
            if r["rep"]:
                us.setdefault((b, cfg), []).append(r["rep"]["median_us"])
            emit(
                ev="run", B=b, live=r["live"], mode=mode, cfg=cfg, absorb=r["absorb"], secs=round(time.time() - t0, 1), build_s=r["build_s"], stats=r["stats"],
                same_on_devices=r["same_on_devices"], replay=r["rep"], canary=r["canary"], l1=r["l1"], sha=sha(r["outs"], a.steps),
            )  # fmt: skip
            if not r["l1"]["ok"]:
                emit(ev="STOP", reason="L1 gate", B=b, mode=mode, cfg=cfg, **r["l1"])
                rc = rc or 4
                break
        for b in bs:
            v = {}
            for name, k1, k2 in (
                ("off_vs_on_eager", (b, "eager", "off"), (b, "eager", "on")),
                ("off_vs_on_traced", (b, "traced", "off"), (b, "traced", "on")),
                ("eager_vs_traced_off", (b, "eager", "off"), (b, "traced", "off")),
                ("eager_vs_traced_on", (b, "eager", "on"), (b, "traced", "on")),
            ):
                if k1 in res and k2 in res:
                    v[name] = same(res[k1], res[k2], lives[b], a.steps)
            if not v:
                continue
            good = all(x["live"] for x in v.values())
            if not good:
                rc = rc or 1
            emit(
                ev="verdict",
                B=b,
                ok=good,
                sha_off=sha(res[(b, "eager", "off")], a.steps) if (b, "eager", "off") in res else None,
                **v,
            )
            if (b, "off") in us and (b, "on") in us:
                emit(ev="gain", B=b, **gain(us[(b, "off")], us[(b, "on")]))
        if tracker:
            emit(ev="tracker_report", report=tracker.log)
    finally:
        ttnn.close_mesh_device(mesh)
        if len(chips) > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    emit(ev="done", rc=rc, elapsed_s=round(time.time() - t_start))
    return rc


if __name__ == "__main__":
    sys.exit(main())

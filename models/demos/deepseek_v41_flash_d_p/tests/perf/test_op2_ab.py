# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""OP.2 (OWNER-delegated, OP.1 follow-up): is the 1x8k chunk slower with FABRIC_PROGRAMS=mesh? An interleaved A/B.

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode; the gate's walls env). The chunk is exactly the
ladder's 1x8k rung (tests/packed/test_packed_walls._ladder, ladder_common.packed_ladder's harness): one 8192-token
segment of a GluedChunk under PACKED=on / PACKED_GLUED=on (a lone segment at row 0 runs the single path,
PackedChunk.trivial), slot 0 of the serving runtime's KV cache, at history h, steady (write_start = start) and resumed
(write_start = start + 128), the real previous chunk untimed before every timed one, the clock from the engine input
(made before it) to the sync after the last layer.

Per cell (h, kind), the OP2_SIDES sides (default A,B; the first the reference; SIDE_SETS: A = FABRIC_PROGRAMS=per_chip,
B = mesh; call-time switches, every side's programs warmed first):
- OP2_PAIRS rounds, ABBA order (round i runs the sides in order when i is even, reversed when odd; OP2_ORDER=shuffle:
  a seeded random order every round), program-cache misses refused, each timed run's wall and host enqueue (the clock
  to the last layer's enqueue, before the sync): median per side, per round each side's difference to the reference,
  how many rounds it is slower;
- OP2_PROF profiled chunks a side (real-time profiler) with every ``ttnn.bringup.ds41`` callable wrapped: per op and
  caller (window_send / snapshot_send / gather_engine ...) the host us a call, the device us a call (the slowest
  chip's programs of the call), the device wait before the call's first program on its chip (the gap after the chip's
  previous program: a device waiting on the host), and the chunk's device ms (slowest chip).
Timing only: bytes are compared by tests/test_op1_mesh_programs.py. Writes OP2_OUT (json).

    <the gate's walls env> OP2_POS=51200,131072,262144,1024000 OP2_PAIRS=12 OP2_PROF=3 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_op2_ab.py
"""

from __future__ import annotations

import importlib
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, misses_allowed, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("OP2_POS", "OP2_PAIRS", "OP2_PROF", "OP2_OUT", "OP2_KINDS", "OP2_SIDES", "OP2_ORDER")
BATCH_LAYERS = "executed"
POS = (51200, 131072, 262144, 1024000)
# the sides (OP2_SIDES, the first the reference); the report's one-segment sides W / S / WS ran with a temporary
# FABRIC_PROGRAMS_ONE_SEG switch, reverted (OP.2: no gain to keep)
SIDE_SETS = {
    "A": (("FABRIC_PROGRAMS", "per_chip"),),
    "B": (("FABRIC_PROGRAMS", "mesh"),),
}
SEG = 8192


def _ints(name, default):
    v = os.environ.get(name, "").strip()
    return [int(x) for x in v.split(",") if x.strip()] if v else list(default)


class OpTimer:
    """perf_counter wrappers on every ``ttnn.bringup.ds41`` callable (active while ``on``): per call (op, caller) the
    host ns and the device-operation id range it launched (joined with the real-time records afterwards)."""

    def __init__(self, monkeypatch):
        import ttnn

        self.on, self.depth, self.calls = False, 0, []
        mod = ttnn.bringup.ds41
        for name in dir(mod):
            if name.startswith("_") or name.endswith("_t") or name[0].isupper():
                continue
            fn = getattr(mod, name)
            if not callable(fn) or isinstance(fn, type) or type(fn).__name__ == "module":
                continue
            monkeypatch.setattr(mod, name, self._wrap(fn, name))

    def _wrap(self, fn, label):
        import ttnn

        def g(*a, **k):
            if not self.on or self.depth:
                return fn(*a, **k)
            f = sys._getframe(1)
            caller = f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"
            self.depth += 1
            i0 = ttnn._ttnn.get_device_operation_id()
            t = time.perf_counter_ns()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter_ns() - t
                self.depth -= 1
                self.calls.append((label, caller, dt, i0, ttnn._ttnn.get_device_operation_id()))

        return g


def _per_op(calls, recs, to_chip) -> dict:
    """{op|caller: {calls, host_us, dev_us, wait_us}} of one profiled chunk: dev_us the slowest chip's summed program
    ns of each call; wait_us per call the largest gap on a chip between its previous program's end and the call's
    first program's start there."""
    per_chip = defaultdict(list)  # chip -> [(start, end, id)]
    for i, chips in recs.items():
        for d, e in chips.items():
            per_chip[to_chip(d)].append((e[1], e[2], i))
    prev_end = {}
    for c, lst in per_chip.items():
        lst.sort()
        last = None
        for st, en, i in lst:
            if last is not None:
                prev_end[(c, i)] = last
            last = en if last is None else max(last, en)
    out = defaultdict(lambda: {"calls": 0, "host_us": 0.0, "dev_us": 0.0, "wait_us": 0.0})
    for label, caller, host_ns, i0, i1 in calls:
        row = out[f"{label}|{caller}"]
        row["calls"] += 1
        row["host_us"] += host_ns / 1e3
        ns, first = defaultdict(float), {}
        for i in range(i0, i1):
            for d, e in recs.get(i, {}).items():
                c = to_chip(d)
                ns[c] += e[0]
                if c not in first or e[1] < first[c][0]:
                    first[c] = (e[1], i)
        row["dev_us"] += max(ns.values()) / 1e3 if ns else 0.0
        waits = [st - prev_end[(c, i)] for c, (st, i) in first.items() if (c, i) in prev_end]
        row["wait_us"] += max(0.0, max(waits)) / 1e3 if waits else 0.0
    return dict(out)


@pytest.mark.timeout(4 * 3600)
def test_op2_ab(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.common.bringup.testing import profiler
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "OP.2 measures DECODER_SKIP=decode"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    pos = _ints("OP2_POS", POS)
    n_pairs = int(os.environ.get("OP2_PAIRS", "12"))
    n_prof = int(os.environ.get("OP2_PROF", "3"))
    kinds = [k for k in os.environ.get("OP2_KINDS", "steady,resumed").split(",") if k]
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", "1")
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    st0 = runtime.state(kv, 0)
    timer = OpTimer(monkeypatch)
    out = os.environ.get("OP2_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/op2/ab.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sides = [x for x in os.environ.get("OP2_SIDES", "A,B").split(",") if x]
    ref = sides[0]
    report = {
        "meta": {"layers": list(layers), "chunk": CHUNK, "pairs": n_pairs, "prof": n_prof},
        "sides": {k: SIDE_SETS[k] for k in sides},
    }

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    enq = [0.0]

    def harness(h, prev, ws, prof=False):
        s = h - (SEG if prev else 0)
        w = s + L.REPLAY if (ws and not prev) else None
        desc = GluedChunk(CHUNK, (Segment(0, s, s + SEG, w),))
        ids = [text[s : s + SEG].long()]
        inp = PD.make_input(mesh_device, desc, ids)  # (the engine's H2D: before the clock)
        model.sync()
        if prof:
            profiler.enable(mesh_device, rt=True)
            profiler.set_layer(None)
            timer.calls, timer.on = [], True
        t0 = time.time()
        res = None
        try:
            nat = PD.ids_from_input(mesh_device, inp, desc)
            PD.run_chunk(model, desc, nat, [st0], layers, last=False, inp=inp)
            enq[0] = (time.time() - t0) * 1e3  # (the host's enqueue of the whole chunk, before the sync)
            model.sync()
            wall = (time.time() - t0) * 1e3
            if prof:
                timer.on = False
                profiler.signpost("end")
                profiler.finish_rt()
                pr = profiler.result()
                chip_of = pr["dev_to_chip"]
                res = (L._device(pr), _per_op(timer.calls, pr["rt_records"], lambda d: chip_of.get(int(d), int(d))))
        finally:
            timer.on = False
            if prof:
                profiler.disable()
            ttnn.deallocate(inp)
        return wall, res

    def side_ctx(side):
        st = ExitStack()
        for k, v in SIDE_SETS[side]:
            st.enter_context(_pc.switch(k, v))
        return st

    def one(h, ws, side):
        with side_ctx(side):
            harness(h, True, ws)
            w = round(harness(h, False, ws)[0], 2)
            enqs[side].append(round(enq[0], 2))
            return w

    enqs = {k: [] for k in sides}
    shuffle = os.environ.get("OP2_ORDER", "abba") == "shuffle"  # (a seeded random side order every round)
    rng = random.Random(2)
    builds = 0
    t_all = time.time()
    try:
        with packed("on"), _pc.switch("PACKED_GLUED", "on"):
            for h in pos:
                for kind in kinds:
                    ws = kind == "resumed"
                    name = f"{kind}|{h}"
                    for side in sides:
                        w = warm_up(mesh_device, lambda: one(h, ws, side))
                        assert w["warm"], f"{name} {side}: not warm"
                    e0 = cache_entries(mesh_device)
                    walls = {k: [] for k in sides}
                    enqs.update({k: [] for k in sides})
                    misses_allowed(mesh_device, False)
                    try:
                        for i in range(n_pairs):
                            for side in rng.sample(sides, len(sides)) if shuffle else (sides[::-1] if i % 2 else sides):
                                walls[side].append(one(h, ws, side))
                    finally:
                        misses_allowed(mesh_device, True)
                    prof = {}
                    for side in sides if n_prof else ():
                        runs = []
                        with side_ctx(side):
                            for _ in range(n_prof):
                                harness(h, True, ws)
                                runs.append(harness(h, False, ws, prof=True)[1])
                        keys = sorted({k for _, ops in runs for k in ops})
                        prof[side] = {
                            "device_ms": round(statistics.median(d for d, _ in runs), 3),
                            "ops": {
                                k: {
                                    f: round(statistics.median(ops.get(k, {}).get(f, 0.0) for _, ops in runs), 2)
                                    for f in ("calls", "host_us", "dev_us", "wait_us")
                                }
                                for k in keys
                            },
                        }
                    e1 = cache_entries(mesh_device)
                    nb = -1 if e0 is None or e1 is None else e1 - e0
                    builds = max(builds, nb)
                    vs = {}
                    for side in sides[1:]:
                        diffs = [b - a for a, b in zip(walls[ref], walls[side])]
                        vs[side] = {
                            "diff_median": round(statistics.median(diffs), 3),
                            "slower_pairs": sum(d > 0 for d in diffs),
                            "pairs": len(diffs),
                        }
                    cell = {
                        "walls": walls,
                        "enqueue": {k: list(v) for k, v in enqs.items()},
                        "median": {k: statistics.median(v) for k, v in walls.items()},
                        "vs_ref": vs,
                        "prof": prof,
                        "builds": nb,
                    }
                    if "B" in vs:  # (A / B: the per_chip / mesh pair's fields)
                        cell.update(diff_median=vs["B"]["diff_median"], mesh_slower_pairs=vs["B"]["slower_pairs"])
                        cell["pairs"] = vs["B"]["pairs"]
                    report[name] = cell
                    print(
                        f"OP2 {name}: "
                        + ", ".join(f"{k} {cell['median'][k]:.2f}" for k in sides)
                        + " ms; vs "
                        + ref
                        + ": "
                        + ", ".join(
                            f"{k} {v['diff_median']:+.2f} ms, slower in {v['slower_pairs']}/{v['pairs']}"
                            for k, v in vs.items()
                        )
                        + "; device "
                        + ", ".join(f"{k} {p['device_ms']:.2f}" for k, p in prof.items())
                        + f"; builds {nb}",
                        flush=True,
                    )
                    for k in sorted({o for p in prof.values() for o in p["ops"]}):
                        if not k.startswith(("layer_send", "gather_engine", "chunk_program")):
                            continue
                        print(
                            f"  {k}: "
                            + "; ".join(
                                f"{sd} calls {p['ops'].get(k, {}).get('calls', 0)} host us "
                                f"{p['ops'].get(k, {}).get('host_us', 0):.0f} dev us "
                                f"{p['ops'].get(k, {}).get('dev_us', 0):.0f} wait us "
                                f"{p['ops'].get(k, {}).get('wait_us', 0):.0f}"
                                for sd, p in prof.items()
                            ),
                            flush=True,
                        )
                    dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"OP2 A/B -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("op2_ab_out", out)
    assert builds <= 0, f"program builds after warm-up: {builds}"

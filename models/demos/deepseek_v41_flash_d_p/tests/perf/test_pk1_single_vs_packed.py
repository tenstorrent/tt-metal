# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PK.1 (OWNER 2026-12-03, investigation): why one 8192-token segment on the packed path (1x8k) is slower than one
8192-token request on the single path, op by op.

One load (the serving runtime's slots, as test_packed_walls' ladder), at each PK1_POS history and for each kind
(steady: write_start = start; resumed: write_start = start + 128) and each PK1_CASES case:
    single_priv   the single-request path as the single ladder runs it (test_skip_positions._point: begin_chunk +
                  embed + layer over a private model.new_state)
    single_slot   the same chunk through the serving entry's single path (runtime._run over slot 0's served state,
                  no acks): the single path with the served-cache writes the packed path also does
    1x8k, 2x4k, 4x2k, 4x1792s, 8x1k   the packed ladder's harness chunk (ladder_common.packed_ladder's chunk: every
                  segment its own slot at history h, the real previous chunk first, the order rotated each run)
Each: PK1_WALLS timed walls after warm-up (median, program-cache misses refused), PK1_RUNS real-time profiled runs
with every call (testing/profiler enable(rt=True, calls=True)), each call tagged with its layer (model.layer wrapped;
-1 = before layer 0), and one host cProfile run. Writes PK1_OUT (json): per run the per-(layer, op) device ms on the
run's slowest chip and the max over chips, per-chip sums / spans / busy unions, the median run's calls; the analysis
is offline (the report).
PK1_FILL (priv, slots): before a history's cases, fill the private state / every slot with the real chunks [0, h)
(the ladder's history is otherwise rows no chunk wrote: only the previous chunk is real). PK1_SIDES: call-time
switches for some cases (``_sides``), keys "<case>|<kind>|<h>|<side>".

    BRINGUP_CHUNK=8192 <PL.3's packed switches> PK1_POS=51200,1024000 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk1_single_vs_packed.py
"""

from __future__ import annotations

import contextlib
import cProfile
import importlib
import json
import os
import pstats
import statistics
import time
from collections import defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "PK1_POS",
    "PK1_CASES",
    "PK1_KINDS",
    "PK1_RUNS",
    "PK1_WALLS",
    "PK1_OUT",
    "PK1_CPROF",
    "PK1_FILL",
    "PK1_SIDES",
)
BATCH_POS_VARS = ("PK1_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096
REPLAY = 128
SINGLE = ("single_priv", "single_slot")


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def _sides() -> list:
    """PK1_SIDES "name:KEY=v&KEY=v@case/case,..." (call-time switches for the listed cases, one load); the base side
    (no switch, every case) always first."""
    out = [("base", [], None)]
    for part in _env_list("PK1_SIDES", []):
        name, _, rest = part.partition(":")
        kvs, _, cs = rest.partition("@")
        sw = [tuple(x.split("=", 1)) for x in kvs.split("&") if x]
        out.append((name, sw, set(cs.split("/")) if cs else None))
    return out


def _spans(recs: dict, to_chip) -> dict:
    """{chip: (sum of program ns, span ns, busy-union ns)} from the real-time records."""
    iv = defaultdict(list)
    tot = defaultdict(float)
    for chips in recs.values():
        for d, e in chips.items():
            c = to_chip(d)
            iv[c].append((e[1], e[2]))
            tot[c] += e[0]
    out = {}
    for c, xs in iv.items():
        xs.sort()
        busy, cs, ce = 0.0, None, None
        for s, e in xs:
            if cs is None or s > ce:
                if cs is not None:
                    busy += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        if cs is not None:
            busy += ce - cs
        out[c] = (tot[c], xs[-1][1] - xs[0][0] if xs else 0.0, busy)
    return out


def _digest(pr: dict, keep_calls: bool) -> dict:
    """One profiled run -> per-chip totals, per (layer|op|shape) rows on the slowest chip, optionally every call."""
    chip_of = pr["dev_to_chip"]
    to_chip = lambda d: chip_of.get(int(d), int(d))  # noqa: E731
    sp = _spans(pr["rt_records"], to_chip)
    slow = max(sp, key=lambda c: sp[c][0])
    agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0])  # calls, ns slowest chip, ns max chip, host ns, programs
    calls = []
    seen_ids = 0
    for c in pr["calls"]:
        d = c.get("ns_dev") or {}
        layer = c.get("layer")
        layer = -1 if layer is None else int(layer)
        sec = (c.get("key") or "").split(".", 1)[-1] if c.get("key") else ""
        k = f"{layer}|{c['op']}|{(c.get('shape') or '')[:70]}"
        a = agg[k]
        a[0] += 1
        a[1] += d.get(slow, 0.0)
        a[2] += max(d.values()) if d else 0.0
        a[3] += c.get("host_ns", 0.0)
        a[4] += c.get("programs", 0)
        seen_ids += c.get("programs", 0)
        if keep_calls:
            calls.append(
                {
                    "layer": layer,
                    "sec": sec,
                    "op": c["op"],
                    "shape": (c.get("shape") or "")[:120],
                    "kw": str(c.get("kw") or "")[:200],
                    "slow": round(d.get(slow, 0.0) / 1e3, 1),
                    "max": round(max(d.values()) / 1e3 if d else 0.0, 1),
                    "chips_on": sum(1 for v in d.values() if v > 0),
                    "host_us": round(c.get("host_ns", 0.0) / 1e3, 1),
                    "gap_us": round(c.get("gap_ns", 0.0) / 1e3, 1),
                    "progs": c.get("programs", 0),
                }
            )
    # programs no wrapped call launched ("(other)"), per section on the slowest chip
    other = defaultdict(float)
    for key, rows in pr["op_ns"].items():
        for r in rows:
            if r["op"] == "(other)":
                other[key] += r["ns_dev"].get(slow, 0.0)
    return {
        "slow_chip": slow,
        "device_ms": round(sp[slow][0] / 1e6, 3),
        "chips": {str(c): [round(v / 1e6, 3) for v in t] for c, t in sp.items()},
        "timeline": pr.get("timeline_rt"),
        "sections": {k: round(v / 1e6, 3) for k, v in pr["kernel_ns"].items()},
        "agg": {
            k: [v[0], round(v[1] / 1e6, 4), round(v[2] / 1e6, 4), round(v[3] / 1e6, 4), v[4]] for k, v in agg.items()
        },
        "other": {k: round(v / 1e6, 4) for k, v in other.items()},
        "ncalls": len(pr["calls"]),
        "calls": calls,
    }


@pytest.mark.timeout(7200)
def test_pk1_single_vs_packed(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    cases = _env_list("PK1_CASES", ["single_priv", "single_slot", "1x8k", "2x4k", "4x2k", "4x1792s", "8x1k"])
    kinds = _env_list("PK1_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("PK1_POS", ["51200", "1024000"])]
    cprof_cases = set(_env_list("PK1_CPROF", ["single_priv", "single_slot", "1x8k", "4x2k", "8x1k"]))
    runs = int(os.environ.get("PK1_RUNS", "3"))
    walls_n = int(os.environ.get("PK1_WALLS", "10"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max([len(L.CASES[c]) for c in cases if c in L.CASES] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    orig_layer = model.layer

    def tagged_layer(i, *a, **k):  # (each call's layer for the per-(layer, op) match)
        profiler.set_layer(i)
        try:
            return orig_layer(i, *a, **k)
        finally:
            profiler.set_layer(None)

    monkeypatch.setattr(model, "layer", tagged_layer)
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    mesh = mesh_device
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "cap": want, "runs": runs, "walls": walls_n}}
    out = os.environ.get("PK1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/pk1/profile.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    it = [0]

    def dump():
        with open(out, "w") as f:
            json.dump(report, f)

    try:
        for h in pos:
            priv = model.new_state(h + CHUNK) if "single_priv" in cases else None
            try:
                fill = set(_env_list("PK1_FILL", []))
                if fill:
                    t_f = time.time()
                    for s0 in range(0, h - CHUNK + 1, CHUNK):
                        toks = text[s0 : s0 + CHUNK].long()
                        if "priv" in fill and priv is not None:
                            model.state = priv
                            model.begin_chunk(toks, s0, last=False)
                            hh = model.embed(toks)
                            for i in layers:
                                h2 = orig_layer(i, hh, s0, priv)
                                model.free(hh)
                                hh = h2
                            model.free(hh)
                        if "slots" in fill:
                            for k in range(nmax):
                                inp = runtime.make_chunk_input(
                                    text[k * SHIFT + s0 : k * SHIFT + s0 + CHUNK].tolist(), s0
                                )
                                runtime._run(inp, kv, k, s0, s0 + CHUNK, acks=False)
                                ttnn.deallocate(inp)
                        model.sync()
                    print(f"PK1 fill {sorted(fill)} [0, {h}) in {time.time() - t_f:.1f} s", flush=True)
                todo = [(sd, sw, c) for sd, sw, cs in _sides() for c in cases if cs is None or c in cs]
                for side, sw, case in todo:
                    for kind in kinds:
                        ws = kind == "resumed"
                        if case in SINGLE:

                            def run(prev, prof=False, cprof=None, case=case, ws=ws):
                                s = h - CHUNK if prev else h
                                toks = text[s : s + CHUNK].long()
                                w = s + REPLAY if (ws and not prev) else None
                                inp = runtime.make_chunk_input(toks.tolist(), s) if case == "single_slot" else None
                                model.sync()
                                if prof:
                                    profiler.enable(mesh, rt=True, calls=True)
                                    profiler.set_layer(None)
                                    profiler.signpost("chunk_input")
                                if cprof is not None:
                                    cprof.enable()
                                t0 = time.time()
                                res = None
                                try:
                                    if case == "single_priv":
                                        model.state = priv  # (as _point: new_state makes itself the active state)
                                        model.begin_chunk(toks, s, last=False, write_start=w)
                                        hh = model.embed(toks)
                                        for i in layers:
                                            h2 = model.layer(i, hh, s, priv)
                                            model.free(hh)
                                            hh = h2
                                        model.free(hh)
                                    else:
                                        runtime._run(inp, kv, 0, s, s + CHUNK, acks=False, write_start=w)
                                    model.sync()
                                    wall = (time.time() - t0) * 1e3
                                    if cprof is not None:
                                        cprof.disable()
                                    if prof:
                                        profiler.signpost("end")
                                        profiler.finish_rt()
                                        res = profiler.result()
                                finally:
                                    if prof:
                                        profiler.disable()
                                    if inp is not None:
                                        ttnn.deallocate(inp)
                                return wall, res

                        else:
                            lens = L.CASES[case]
                            n = len(lens)
                            states = [runtime.state(kv, k) for k in range(n)]
                            make = (
                                (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
                                if case == "4x2k"
                                else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
                            )

                            def run(prev, prof=False, cprof=None, lens=lens, n=n, states=states, make=make, ws=ws):
                                order = [(k + it[0]) % n for k in range(n)]
                                segs, ids, sts = [], [], []
                                for k in order:
                                    s = h - (lens[k] if prev else 0)
                                    w = s + REPLAY if (ws and not prev) else None
                                    segs.append(Segment(k, s, s + lens[k], w))
                                    ids.append(text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                                    sts.append(states[k])
                                desc = make(segs)
                                inp = PD.make_input(mesh, desc, ids)
                                model.sync()
                                if prof:
                                    profiler.enable(mesh, rt=True, calls=True)
                                    profiler.set_layer(None)
                                    profiler.signpost("chunk_input")
                                if cprof is not None:
                                    cprof.enable()
                                t0 = time.time()
                                res = None
                                try:
                                    nat = PD.ids_from_input(mesh, inp, desc)
                                    PD.run_chunk(model, desc, nat, sts, layers, last=False, inp=inp)
                                    model.sync()
                                    wall = (time.time() - t0) * 1e3
                                    if cprof is not None:
                                        cprof.disable()
                                    if prof:
                                        profiler.signpost("end")
                                        profiler.finish_rt()
                                        res = profiler.result()
                                finally:
                                    if prof:
                                        profiler.disable()
                                    ttnn.deallocate(inp)
                                return wall, res

                        ctx = [packed("on"), _pc.switch("PACKED_GLUED", "on")] if case not in SINGLE else []
                        ctx += [_pc.switch(k, v) for k, v in sw]
                        with contextlib.ExitStack() as es:
                            for c in ctx:
                                es.enter_context(c)

                            def one_run():
                                run(True)
                                w, _ = run(False)
                                it[0] += 1
                                return round(w, 1)

                            t = L.time_kind(mesh, one_run, runs=walls_n)
                            digs = []
                            for r in range(runs):
                                run(True)
                                _, pr = run(False, prof=True)
                                it[0] += 1
                                digs.append(_digest(pr, keep_calls=True))
                                del pr
                            order = sorted(range(runs), key=lambda i: digs[i]["device_ms"])
                            mid = order[len(order) // 2]
                            for i, d in enumerate(digs):
                                if i != mid:
                                    d["calls"] = []
                            cp = None
                            if case in cprof_cases:
                                run(True)
                                prof = cProfile.Profile()
                                cw, _ = run(False, cprof=prof)
                                it[0] += 1
                                st = pstats.Stats(prof)
                                rows = []
                                for (fn, ln, name), (cc, nc, tt, ct, _) in st.stats.items():
                                    rows.append(
                                        (
                                            f"{os.path.relpath(fn) if fn.startswith('/') else fn}:{ln}:{name}",
                                            nc,
                                            tt * 1e3,
                                            ct * 1e3,
                                        )
                                    )
                                rows.sort(key=lambda x: -x[2])
                                top_tt = [[a, b, round(c, 3), round(d, 3)] for a, b, c, d in rows[:80]]
                                rows.sort(key=lambda x: -x[3])
                                top_ct = [[a, b, round(c, 3), round(d, 3)] for a, b, c, d in rows[:120]]
                                cp = {"wall": round(cw, 1), "tottime": top_tt, "cumtime": top_ct}
                        key = f"{case}|{kind}|{h}" + ("" if side == "base" else f"|{side}")
                        dev = statistics.median(d["device_ms"] for d in digs)
                        report[key] = {
                            "wall": t["wall"],
                            "walls": t["runs"],
                            "spread": t["spread"],
                            "device": dev,
                            "runs": digs,
                            "mid": mid,
                            "cprofile": cp,
                        }
                        print(
                            f"PK1 {case} {kind} p{h} {side}: wall {t['wall']} (spread {t['spread']}), device {dev:.2f} "
                            f"(runs {[d['device_ms'] for d in digs]}), host exposed {t['wall'] - dev:.1f}, calls "
                            f"{digs[mid]['ncalls']}, timeline {digs[mid]['timeline']}",
                            flush=True,
                        )
                        dump()
            finally:
                if priv is not None:
                    priv.free()
    finally:
        for key in [k for k in runtime._states if k[0] == id(kv)]:
            try:
                runtime._states.pop(key).free()
            except Exception as e:  # noqa: BLE001
                print(f"state free: {e}")
        for tt in kv.contract.by_config.values():
            if tt.is_allocated():
                ttnn.deallocate(tt)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"PK1 report -> {out}", flush=True)
    metrics.record("pk1_profile_out", out)

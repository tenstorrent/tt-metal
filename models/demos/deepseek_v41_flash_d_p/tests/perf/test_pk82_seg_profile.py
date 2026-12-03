# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PK8.2 (perf, OWNER 2026-12-02): where 8 x 1k's extra device time a packed chunk goes against 4 x 2k.

The packed ladder's harness chunk (tests/packed/ladder_common.packed_ladder: every segment its own serving slot at
history h, the real previous chunk first, the segments' order rotated every iteration), at each PK82_POS history and
for each PK82_CASES case: PK82_WALLS timed walls (median, program-cache misses refused) and PK82_RUNS real-time
profiled runs with the per-call rows (testing/profiler enable(rt=True, calls=True)); per section and per (section, op)
the median over the runs of the slowest chip's ms (summed over the layers). Prints the 8x1k - 4x2k delta per section
and per op, and the per-chip spread of the attention ops (the lanes' load balance). PK82_SIDES (optional,
"name:KEY=v+KEY=v,name2:...") repeats everything for each side with those call-time switches (tests/packed/
packed_common.switch), in one load.

    BRINGUP_CHUNK=8192 <the gate's packed switches> PK82_POS=131072,1024000 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk82_seg_profile.py
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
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
BATCH_ITEM_VARS = ("PK82_POS", "PK82_CASES", "PK82_RUNS", "PK82_WALLS", "PK82_SIDES", "PK82_OUT")
BATCH_POS_VARS = ("PK82_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x for x in v.split(",") if x.strip()] if v else default


def _sides():
    v = os.environ.get("PK82_SIDES", "").strip()
    if not v:
        return [("default", [])]
    out = []
    for part in v.split(","):
        name, _, kv = part.partition(":")
        out.append((name, [tuple(x.split("=", 1)) for x in kv.split("+") if x]))
    return out


def _op_key(op: str) -> str:
    return re.sub(r"\s+", " ", op)[:80]


def _wrap_unpatched(monkeypatch):
    """The real-time profiler's call rows come from ttnn's FastOperation; the nanobind-only fork ops (layer_send,
    chunk_program, gather_engine) would land in "(other)": record their id ranges the same way."""
    import ttnn

    for name in ("layer_send", "chunk_program", "gather_engine"):
        fn = getattr(ttnn.bringup.ds41, name, None)
        if fn is None:
            continue

        def make(fn=fn, name=name):
            def call(*args, **kwargs):
                P = profiler._P
                if P.get("mesh") is None or not P.get("rt") or P.get("depth"):
                    return fn(*args, **kwargs)
                i0 = ttnn._ttnn.get_device_operation_id()
                out = fn(*args, **kwargs)
                i1 = ttnn._ttnn.get_device_operation_id()
                if i1 > i0 and P.get("current_full") is not None:
                    shp = f"io{len(args[0])} v{len(args[2]) if len(args) > 2 else 0}" if name == "layer_send" else ""
                    P["calls"].append(
                        {
                            "key": P["current_full"],
                            "layer": P.get("layer"),
                            "op": f"bringup.{name}",
                            "shape": shp,
                            "mem": "",
                            "host_ns": 0.0,
                            "ids": (i0, i1),
                        }
                    )
                return out

            return call

        monkeypatch.setattr(ttnn.bringup.ds41, name, make())


@pytest.mark.timeout(3600)
def test_pk82_seg_profile(mesh_device, monkeypatch):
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
    cases = _env_list("PK82_CASES", ["4x2k", "8x1k"])
    pos = [int(x) for x in _env_list("PK82_POS", ["131072", "1024000"])]
    runs = int(os.environ.get("PK82_RUNS", "3"))
    walls_n = int(os.environ.get("PK82_WALLS", "10"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    _wrap_unpatched(monkeypatch)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    mesh = mesh_device
    report = {}
    it = [0]
    try:
        for side, sw in _sides():
            with contextlib.ExitStack() as es:
                for k, v in sw:
                    es.enter_context(_pc.switch(k, v))
                for case in cases:
                    lens = L.CASES[case]
                    n = len(lens)
                    states = [runtime.state(kv, k) for k in range(n)]
                    make = (
                        (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
                        if case == "4x2k"
                        else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
                    )

                    def chunk(h, prev):
                        order = [(k + it[0]) % n for k in range(n)]
                        segs, ids, sts = [], [], []
                        for k in order:
                            s = h - (lens[k] if prev else 0)
                            segs.append(Segment(k, s, s + lens[k], None))
                            ids.append(text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                            sts.append(states[k])
                        return make(segs), ids, sts

                    def run(h, prev, prof=False):
                        desc, ids, sts = chunk(h, prev)
                        inp = PD.make_input(mesh, desc, ids)
                        model.sync()
                        if prof:
                            profiler.enable(mesh, rt=True, calls=True)
                            profiler.set_layer(None)
                        t0 = time.time()
                        res = None
                        try:
                            nat = PD.ids_from_input(mesh, inp, desc)
                            PD.run_chunk(model, desc, nat, sts, layers, last=False, inp=inp)
                            model.sync()
                            wall = (time.time() - t0) * 1e3
                            if prof:
                                profiler.signpost("end")
                                profiler.finish_rt()
                                res = profiler.result()
                        finally:
                            if prof:
                                profiler.disable()
                            ttnn.deallocate(inp)
                        return wall, res

                    with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                        for h in pos:

                            def one_run():
                                run(h, True)
                                w, _ = run(h, False)
                                it[0] += 1
                                return round(w, 1)

                            t = L.time_kind(mesh, one_run, runs=walls_n)
                            secs, ops, chips, devs = defaultdict(list), defaultdict(list), defaultdict(list), []
                            for _ in range(runs):
                                run(h, True)
                                _, pr = run(h, False, prof=True)
                                it[0] += 1
                                devs.append(L._device(pr))
                                for sec, ns in pr["kernel_ns"].items():
                                    secs[sec].append(ns / 1e6)
                                agg, agg_dev, cnt = (
                                    defaultdict(float),
                                    defaultdict(lambda: defaultdict(float)),
                                    defaultdict(int),
                                )
                                for full_key, rows in pr["op_ns"].items():
                                    sec = re.sub(r"^L\d+\.", "", full_key)
                                    for r in rows:
                                        key = f"{sec} | {_op_key(r['op'])} {r.get('shape', '') if 'layer_send' in r['op'] else ''}"
                                        agg[key] += r["ns"] / 1e6
                                        cnt[key] += r["calls"]
                                        for c, v in r["ns_dev"].items():
                                            agg_dev[key][c] += v / 1e6
                                for key, d in agg_dev.items():  # (per chip summed, then the slowest chip: as sections)
                                    ops[key].append((max(d.values()) if d else agg[key], cnt[key]))
                                for key, d in agg_dev.items():
                                    chips[key].append(dict(d))
                            med = lambda xs: statistics.median(xs)  # noqa: E731
                            entry = {
                                "wall": t["wall"],
                                "walls": t["runs"],
                                "device": med(devs),
                                "devices": devs,
                                "sections": {k: round(med(v + [0.0] * (runs - len(v))), 3) for k, v in secs.items()},
                                "ops": {
                                    k: [round(med([m for m, _ in v] + [0.0] * (runs - len(v))), 3), v[0][1]]
                                    for k, v in ops.items()
                                },
                                "chips": {
                                    k: {c: round(statistics.median([d.get(c, 0.0) for d in v]), 3) for c in v[0]}
                                    for k, v in chips.items()
                                },
                            }
                            report[f"{side}|{case}|{h}"] = entry
                            print(
                                f"PK82 {side} {case} p{h}: wall {t['wall']} (runs {t['runs']}), device {med(devs):.2f} "
                                f"(runs {[round(d, 2) for d in devs]})",
                                flush=True,
                            )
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
    out = os.environ.get("PK82_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/pk82/profile.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"PK82 report -> {out}", flush=True)
    for side, _ in _sides():
        for h in pos:
            a, b = report.get(f"{side}|4x2k|{h}"), report.get(f"{side}|8x1k|{h}")
            if a is None or b is None:
                continue
            print(f"\nPK82 {side} p{h}: wall {a['wall']} -> {b['wall']}, device {a['device']:.2f} -> {b['device']:.2f}")
            keys = set(a["sections"]) | set(b["sections"])
            for k in sorted(keys, key=lambda k: -(b["sections"].get(k, 0) - a["sections"].get(k, 0))):
                d = b["sections"].get(k, 0) - a["sections"].get(k, 0)
                if abs(d) >= 0.05:
                    print(f"  sec {k:30s} {a['sections'].get(k, 0):8.2f} {b['sections'].get(k, 0):8.2f} {d:+7.2f}")
            keys = set(a["ops"]) | set(b["ops"])
            dl = sorted(keys, key=lambda k: -(b["ops"].get(k, [0, 0])[0] - a["ops"].get(k, [0, 0])[0]))
            for k in dl[:40]:
                x, y = a["ops"].get(k, [0, 0]), b["ops"].get(k, [0, 0])
                if abs(y[0] - x[0]) >= 0.05:
                    print(f"  op {k:90s} {x[0]:8.2f} ({x[1]:4d}) {y[0]:8.2f} ({y[1]:4d}) {y[0] - x[0]:+7.2f}")
    metrics.record("pk82_profile_out", out)


def _rt_call_ms(mesh, fn, n: int) -> tuple:
    """(max over chips, min over chips) of the mean device ms a call of ``fn`` (n calls, the real-time profiler)."""
    fn()
    profiler.enable(mesh, rt=True)
    profiler.set_layer(None)
    profiler.signpost("x")
    try:
        for _ in range(n):
            fn()
        profiler.signpost("end")
        profiler.finish_rt()
        d = profiler.result()["kernel_ns_dev"].get("x", {})
    finally:
        profiler.disable()
    v = [ns / 1e6 / n for ns in d.values()] or [0.0]
    return round(max(v), 4), round(min(v), 4)


@pytest.mark.timeout(1800)
def test_pk82_glued_send_bench(mesh_device):
    """The glued window send alone (tt/packed_glued.GluedSend) on the model's mesh: device ms a call for 0 / 4 / 8
    active carries, ring pieces on 0 / 4 / 8 slots, the chip filter off / on (mesh only, no model)."""
    if mesh_device is None:
        pytest.skip("device test")
    import torch

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_glued_ops import _per_chip
    from models.demos.deepseek_v41_flash_d_p.tt.packed_glued import GLUED_SEGS, glued_send

    sp, tp = tuple(mesh_device.shape)
    n, R, S = sp * tp, 256, GLUED_SEGS
    g = torch.Generator().manual_seed(0)
    rep = lambda t: _per_chip(mesh_device, t.expand(sp, tp, *t.shape).contiguous(), ttnn.bfloat16)  # noqa: E731
    region = _per_chip(mesh_device, torch.randn(sp, tp, 128 + R + 128 * S, 512, generator=g).bfloat16(), ttnn.bfloat16)
    rows = _per_chip(mesh_device, torch.randn(sp, tp, R, 512, generator=g).bfloat16(), ttnn.bfloat16)
    tails = [rep(torch.randn(128, 512, generator=g).bfloat16()) for _ in range(S)]
    rings = [rep(torch.randn(192, 512, generator=g).bfloat16()) for _ in range(S)]
    snd = glued_send(mesh_device, R)
    out = {}
    for nc in (0, 4, 8):
        for npc in (0, 4, 8):
            for filt in (False, True):
                carries = [(0, 0) if s < nc else None for s in range(S)]
                seg_chips = n // max(nc, npc, 1)
                pieces = [[(64, 0, 192, s * seg_chips + seg_chips - 1)] if s < npc else [] for s in range(S)]
                chips = [(s * seg_chips, s * seg_chips) for s in range(S)] if filt else None
                fn = lambda: snd(region, rows, tails, rings, pieces, carries, chips=chips)  # noqa: E731
                out[(nc, npc, filt)] = _rt_call_ms(mesh_device, fn, 20)
                print(
                    f"PK82 glued send: carries {nc} pieces {npc} filter {filt}: {out[(nc, npc, filt)]} ms (max, min chip)",
                    flush=True,
                )
    for t in [region, rows] + tails + rings:
        ttnn.deallocate(t)

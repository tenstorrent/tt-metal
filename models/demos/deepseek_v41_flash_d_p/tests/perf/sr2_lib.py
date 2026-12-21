# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SR.2: the body of tests/perf/test_sr2_forensic.py (reloaded by the test on every run: the resident keeps test
modules imported, DS41-596)."""

from __future__ import annotations

import contextlib
import gzip
import importlib
import json
import os
import time

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
SHIFT = 4096
SIDES = (("bf16", "bf16"), ("bfp4_rows", "bfp4_rows"))

NOTE: list = []  # (device-operation id at the call, label dict): the wrappers' notes of one profiled run


def _note(label: dict) -> None:
    import ttnn

    if profiler._P.get("rt") and profiler._P.get("mesh") is not None:
        NOTE.append((ttnn._ttnn.get_device_operation_id(), label))


def _wrap(monkeypatch) -> None:
    """The nanobind-only fork ops (chunk_program, gather_engine, layer_send) recorded as calls with their host ns and
    a kind label; the record copy, the 16-bit packs and the engine's drains noted with their rows / slots."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine as GE
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather as HG

    def ge_kind(args):
        plan, vals = args[1], args[2]
        for _, eng in list(GE._ENG.values()):
            if plan is eng.splan:
                return "signal"
            if plan is eng.rplan:
                return "ready"
            if plan is eng.dplan:
                return "derive"
            if plan is eng.plan:
                return "region" if int(vals[0]) == GE.MODE_REGION else "drain"
        return "?"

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
                t0 = time.perf_counter_ns()
                out = fn(*args, **kwargs)
                host = time.perf_counter_ns() - t0
                i1 = ttnn._ttnn.get_device_operation_id()
                if i1 > i0 and P.get("current_full") is not None:
                    shp = ""
                    if name == "gather_engine":
                        shp = ge_kind(args)
                        if shp in ("drain", "region"):
                            shp += f" upto{int(args[2][3])} mask{int(args[2][4])}" if shp == "drain" else ""
                    elif name == "layer_send":
                        shp = f"io{len(args[0])}"
                    P["calls"].append(
                        {
                            "key": P["current_full"],
                            "layer": P.get("layer"),
                            "op": f"bringup.{name}",
                            "shape": shp,
                            "mem": "",
                            "host_ns": float(host),
                            "ids": (i0, i1),
                        }
                    )
                return out

            return call

        monkeypatch.setattr(ttnn.bringup.ds41, name, make())

    orig_copy, orig_rows, orig_targets = HG._copy_records, HG._pack_rows, ttnn.bringup.ds41.ckv_bfp4_rows_targets
    orig_sdpa = ttnn.bringup.ds41.sparse_sdpa

    def stamped(name, fn, *a, **kw):
        """(stamps pass) device-clock stamps on the compute side right before and after ``fn``'s launches."""
        st = STAMP.get("st")
        if st is None:
            return fn(*a, **kw)
        s0 = st("compute")
        out = fn(*a, **kw)
        STAMP["ev"].append((name, STAMP.get("layer"), s0, st("compute")))
        return out

    def copy_records(entries):
        rows = sum(min(-(-hi // 32) * 32, c.slab.rows) - lo // 32 * 32 for c, lo, hi, _ in entries)
        _note({"kind": "record_copy", "entries": len(entries), "rows": int(rows)})
        return stamped(f"record_copy rows{int(rows)}", orig_copy, entries)

    def pack_rows(ckv, loc, a, b):
        _note({"kind": "pack16", "entries": 1, "rows": int(b - a)})
        return stamped(f"pack16 rows{int(b - a)}", orig_rows, ckv, loc, a, b)

    def targets(srcs, rows, src_row0s, ns, row0s, **kw):
        n = int(sum(int(x) for x in ns))
        _note({"kind": "pack16_targets", "entries": len(ns), "rows": n})
        return stamped(f"pack16 rows{n}", orig_targets, srcs, rows, src_row0s, ns, row0s, **kw)

    def sdpa(*a, **kw):
        return stamped("sparse_sdpa", orig_sdpa, *a, **kw)

    monkeypatch.setattr(HG, "_copy_records", copy_records)
    monkeypatch.setattr(HG, "_pack_rows", pack_rows)
    monkeypatch.setattr(ttnn.bringup.ds41, "ckv_bfp4_rows_targets", targets)
    monkeypatch.setattr(ttnn.bringup.ds41, "sparse_sdpa", sdpa)


STAMP: dict = {}  # (stamps pass) "st": gather_hide.Stamps, "ev": [(name, layer, slot before, slot after)], "layer"


def _light_desc(monkeypatch) -> None:
    """The profiler's per-call tensor descriptions cut to shape + dtype (its full _desc reads buffers and memory configs
    of every argument: host time the clean walls do not have)."""

    def desc(t):
        try:
            return {"shape": [int(x) for x in t.shape], "dtype": str(t.dtype).split(".")[-1]}
        except Exception:  # noqa: BLE001
            return {}

    monkeypatch.setattr(profiler, "_desc", desc)
    monkeypatch.setattr(profiler, "_mem_of", lambda *a, **k: "")
    monkeypatch.setattr(profiler, "_kw_of", lambda kwargs: {})


def _dump(path: str, calls_raw: list, notes: list, recs: dict, meta: dict) -> None:
    t0 = min((e[1] for chips in recs.values() for e in chips.values()), default=0.0)
    out = {
        "meta": meta,
        "t0_ns": t0,
        "calls": calls_raw,
        "notes": notes,
        # [id] -> {chip: [ns, start - t0, end - t0, programs]}
        "recs": {
            str(i): {str(c): [round(e[0]), round(e[1] - t0), round(e[2] - t0), e[3]] for c, e in chips.items()}
            for i, chips in recs.items()
        },
    }
    with gzip.open(path, "wt") as f:
        json.dump(out, f)


def main(mesh_device, monkeypatch):
    import ttnn
    from models.demos.common.bringup.testing.profile import cache_entries, misses_allowed, warm_up
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    cells = [c.split("|") for c in os.environ.get("SR2_CELLS", "4x2k|1024000").split(",") if c.strip()]
    cells = [(c, int(h)) for c, h in cells]
    runs = int(os.environ.get("SR2_RUNS", "10"))
    walls_n = int(os.environ.get("SR2_WALLS", "10"))
    stamps_n = int(os.environ.get("SR2_STAMPS", "0"))  # (rounds of the stamps pass a cell: profiled + device clocks)
    sides = SIDES
    if os.environ.get("SR2_SIDES", "").strip():
        sides = tuple((s, s) for s in os.environ["SR2_SIDES"].split(","))
    out_dir = os.environ.get("SR2_DIR", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/sr2/run"
    os.makedirs(out_dir, exist_ok=True)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) if c != "single" else 1 for c, _ in cells)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    _wrap(monkeypatch)
    _light_desc(monkeypatch)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    orig_layer = model.layer

    def layer(i, *a, **kw):
        STAMP["layer"] = int(i)
        st = STAMP.get("st")
        if st is not None:
            STAMP["ev"].append(("layer_start", int(i), st("compute"), None))
        return orig_layer(i, *a, **kw)

    monkeypatch.setattr(model, "layer", layer)
    hmax = max(h for _, h in cells)
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    mesh = mesh_device
    it = [0]
    summary = {"cells": {}, "sides": [s for s, _ in sides], "layers": list(layers), "runs": runs, "walls": walls_n}
    kvs, sts = {}, {}
    try:
        for side, val in sides:  # both formats allocated, each inside its switch, kept together
            with _pc.switch("COMPRESS_KV_SERVED", val):
                kvs[side] = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
                sts[side] = [runtime.state(kvs[side], k) for k in range(nmax)]
            print(f"SR2 side {side}: KV cache + {nmax} states allocated", flush=True)

        def run(side, case, h, prev, prof=False):
            """One chunk of ``case`` at history h (prev: its previous chunk) on side's KV; returns (wall ms, rt result,
            calls before charging)."""
            states = sts[side]
            if case == "single":
                s = h - (CHUNK if prev else 0)
                desc = ChunkDescriptor.single(CHUNK, 0, s, s + CHUNK)
                ids, csts, inp = text[s : s + CHUNK].long(), [states[0]], None
            else:
                lens = L.CASES[case]
                n = len(lens)
                order = [(k + it[0]) % n for k in range(n)]
                segs, ids_l, csts = [], [], []
                for k in order:
                    s = h - (lens[k] if prev else 0)
                    segs.append(Segment(k, s, s + lens[k], None))
                    ids_l.append(text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                    csts.append(states[k])
                desc = ChunkDescriptor.packed(CHUNK, segs) if case == "4x2k" else GluedChunk(CHUNK, tuple(segs))
                inp = PD.make_input(mesh, desc, ids_l)
            model.sync()
            res = raw = None
            if prof:
                NOTE.clear()
                profiler.enable(mesh, rt=True, calls=True)
                profiler.set_layer(None)
                if STAMP.get("arm") is not None:  # (stamps pass: the timed chunk only)
                    STAMP["arm"]()
            if not prof and not prev and STAMP.get("arm_noprof") is not None:  # (stamps pass, no profiler)
                STAMP["arm_noprof"]()
            t0 = time.time()
            try:
                if inp is not None:
                    ids = PD.ids_from_input(mesh, inp, desc)
                PD.run_chunk(model, desc, ids, csts, layers, last=False, inp=inp)
                model.sync()
                wall = (time.time() - t0) * 1e3
                if prof:
                    profiler.signpost("end")
                    raw = [
                        {
                            k: c.get(k)
                            for k in ("key", "layer", "op", "shape", "host_ns", "ids", "ins", "outs")
                            if k in c
                        }
                        for c in profiler._P["calls"]
                    ]
                    profiler.finish_rt()
                    res = profiler.result()
            finally:
                if prof:
                    profiler.disable()
                if inp is not None:
                    ttnn.deallocate(inp)
            return wall, res, raw

        def ctx(side, case):
            es = contextlib.ExitStack()
            es.enter_context(_pc.switch("COMPRESS_KV_SERVED", dict(sides)[side]))
            if case == "single":
                es.enter_context(packed("off"))
            else:
                es.enter_context(packed("on"))
                es.enter_context(_pc.switch("PACKED_GLUED", "on"))
            return es

        def one(side, case, h, prof=False):
            with ctx(side, case):
                run(side, case, h, True)
                w, res, raw = run(side, case, h, False, prof=prof)
            return w, res, raw

        for case, h in cells:
            tag = f"{case}_p{h}"
            print(f"SR2 cell {tag}: warm-up", flush=True)

            def pair():
                ws = []
                for side, _ in sides:
                    ws.append(one(side, case, h)[0])
                it[0] += 1
                return round(sum(ws), 1)

            wu = warm_up(mesh, pair)
            assert wu["warm"], f"{tag}: not warm after {len(wu['walls'])} pair runs"
            e0 = cache_entries(mesh)
            misses_allowed(mesh, False)
            walls = {s: [] for s, _ in sides}
            devs = {s: [] for s, _ in sides}
            pwalls = {s: [] for s, _ in sides}
            try:
                for r in range(walls_n):  # A B A B ... (the order flips every round: no side always first)
                    order = list(sides) if r % 2 == 0 else list(sides)[::-1]
                    for side, _ in order:
                        walls[side].append(round(one(side, case, h)[0], 3))
                    it[0] += 1
                for r in range(runs):
                    order = list(sides) if r % 2 == 0 else list(sides)[::-1]
                    for side, _ in order:
                        w, res, raw = one(side, case, h, prof=True)
                        dev = L._device(res)
                        devs[side].append(round(dev, 4))
                        pwalls[side].append(round(w, 3))
                        recs = res.get("rt_records") or {}
                        _dump(
                            os.path.join(out_dir, f"{tag}_{side}_r{r:02d}.json.gz"),
                            raw,
                            list(NOTE),
                            recs,
                            {
                                "cell": tag,
                                "side": side,
                                "round": r,
                                "order": [s for s, _ in order],
                                "wall_ms": w,
                                "device_ms": dev,
                                "kernel_ns": res.get("kernel_ns"),
                                "kernel_ns_dev": {k: dict(v) for k, v in (res.get("kernel_ns_dev") or {}).items()},
                                "timeline_rt": res.get("timeline_rt"),
                                "markers": res.get("markers"),
                            },
                        )
                        print(f"SR2 {tag} {side} r{r}: device {dev:.3f} wall(profiled) {w:.1f}", flush=True)
                    it[0] += 1
            finally:
                misses_allowed(mesh, True)
            e1 = cache_entries(mesh)
            if stamps_n > 0:
                _stamps_pass(mesh, sides, one, tag, stamps_n, out_dir, it, L)
            summary["cells"][tag] = {
                "walls": walls,
                "devices": devs,
                "profiled_walls": pwalls,
                "warm_up": {k: wu[k] for k in ("walls", "entries", "cache_warm_runs", "settled") if k in wu},
                "program_cache_entries": [e0, e1],
            }
            for side, _ in sides:
                ws = sorted(walls[side])
                ds = sorted(devs[side])
                if not ws or not ds:
                    continue
                print(
                    f"SR2 {tag} {side}: wall med {ws[len(ws) // 2]:.2f} [{ws[0]:.2f}, {ws[-1]:.2f}], device med "
                    f"{ds[len(ds) // 2]:.3f} [{ds[0]:.3f}, {ds[-1]:.3f}]",
                    flush=True,
                )
            with open(os.path.join(out_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=1)
    finally:
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        for side in list(kvs):
            _free(runtime, kvs[side])
    metrics.record("sr2_dir", out_dir)
    print(f"SR2 raw data -> {out_dir}", flush=True)


def _stamps_pass(mesh, sides, one, tag, n, out_dir, it, L) -> None:
    """``n`` interleaved rounds a side of a profiled run with history_gather.TRACE on: gather_hide.Stamps (device clock,
    one core of the compute / gather sub-device, in queue order) at every engine region's start / own end / compute end
    / gather end (gather_hide.LOG), around every deadline drain (DRAIN_LOG) and, from this test's wrappers, around the
    record copy, the 16-bit pack, every sparse_sdpa and at every layer's start. Raw clocks per chip into
    <tag>_<side>_s<r>.json.gz (the real-time records of the same run beside them)."""
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather as HG

    st = gather_hide.stamps(mesh)
    assert st is not None, "SR.2 stamps pass: no gather column (gather_hide.Split) on this mesh"
    gather_hide.warm_stamps(mesh)
    ghz = _ghz(mesh, st)
    for r in range(n):
        order = list(sides) if r % 2 == 0 else list(sides)[::-1]
        for side, _ in order:
            STAMP.clear()
            STAMP.update(st=None, ev=[], layer=None)

            def on():
                gather_hide.LOG.clear()
                gather_hide.DRAIN_LOG.clear()
                gather_hide.DRAIN_KINDS.clear()
                HG.TRACE = []
                STAMP["st"] = st
                STAMP["n0"] = st.n

            try:  # (the previous chunk runs without stamps; they start with the timed chunk)
                w, res, raw = _one_stamped(one, side, tag, on)
                n1 = st.n
                clocks = st.read()
            finally:
                STAMP["st"] = None
                HG.TRACE = None
            res = res or {}
            n0 = STAMP["n0"]
            slots = [i % st.SLOTS for i in range(n0, n1)]
            base = min(int(c[slots[0]]) for c in clocks)
            out = {
                "cell": tag,
                "side": side,
                "round": r,
                "wall_ms": w,
                "device_ms": L._device(res) if res else None,
                "ghz": ghz,
                "n0": n0,
                "slots": slots,
                # [chip] -> clock ticks (from base) of every slot the timed chunk stamped
                "clocks": [[int(c[i]) - base for i in slots] for c in clocks],
                "ev": STAMP["ev"],
                "log": [list(x) for x in gather_hide.LOG],
                "drain_log": [list(x) for x in gather_hide.DRAIN_LOG],
                "drain_kinds": list(gather_hide.DRAIN_KINDS),
                "timeline_rt": res.get("timeline_rt"),
            }
            res = res or {}
            recs = res.get("rt_records") or {}
            _dump(
                os.path.join(out_dir, f"{tag}_{side}_s{r:02d}.json.gz"),
                raw,
                list(NOTE),
                recs,
                {
                    "cell": tag,
                    "side": side,
                    "round": r,
                    "markers": res.get("markers"),
                    "stamps": out,
                    "timeline_rt": res.get("timeline_rt"),
                },
            )
            print(f"SR2 {tag} {side} s{r}: stamps {n1 - n0}, device {out['device_ms']}, wall {w:.2f}", flush=True)
        it[0] += 1


def _one_stamped(one, side, tag, on):
    """``one(side, case, h, prof=True)`` with the stamps armed only for the timed chunk (``on`` is called by the
    harness between the previous chunk and the timed one, through STAMP["arm"])."""
    case, h = tag.rsplit("_p", 1)
    STAMP["arm"] = on
    prof = os.environ.get("SR2_STAMP_PROF", "1") != "0"  # (0: stamps only, the host paced as in a clean run)
    try:
        if not prof:
            on_ = on

            def arm():  # (no profiler: armed right before the timed chunk through the model's first layer call)
                on_()

            STAMP["arm_noprof"] = arm
        return one(side, case, int(h), prof=prof)
    finally:
        STAMP.pop("arm", None)
        STAMP.pop("arm_noprof", None)


def _free(runtime, kv) -> None:
    import ttnn

    for key in [k for k in runtime._states if k[0] == id(kv)]:
        try:
            runtime._states.pop(key).free()
        except Exception as e:  # noqa: BLE001
            print(f"state free: {e}")
    for tt in kv.contract.by_config.values():
        if tt.is_allocated():
            ttnn.deallocate(tt)

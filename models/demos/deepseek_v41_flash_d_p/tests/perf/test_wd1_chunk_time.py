# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WD.1 (overseer 2026-12-05, investigation, no model change): where a chunk's time goes. The wall over the ladder's
device ms, split by device-clock stamps (GZ.1 / PK.2's gather_hide.Stamps) and host timestamps, and the per-op rows
of the non-MoE sections with each program's core count.

One load (the serving runtime's slots, as test_packed_walls' ladder; layers 0-20 under DECODER_SKIP=decode, the gate's
packed env). Cells: WD1_POS (131072, 1024000) x WD1_CASES (ladder_common.CASES keys: 4x2k, 8x1k, 1x8k; and
``single``: one 8192 request through PACKED=off, host ids, as test_host_idle_map's single8192) x WD1_KINDS (steady:
write_start = start; resumed: start + 128). Each timed chunk runs after its real previous chunk (untimed), the segments'
order rotating every iteration (the ladder's harness). Per cell:
- warm-up (testing/profile.warm_up), then WD1_RUNS pairs: a PLAIN chunk (the ladder's clock: ids readback ->
  run_chunk -> sync) and an INSTRUMENTED chunk: test_host_idle_map's Tracker (host marks + device-operation ids at every
  wrapped model call) and device-clock stamps (compute core (0, 0), every chip) at the clock's start ("begin"), at the
  embed's entry, at every layer's entry and after run_chunk returns ("end"); each stamp's host enqueue time kept. The
  plain / instrumented walls give the instrumentation's own cost.
- WD1_FINE runs with a stamp before every section signpost of the WD1_FINE_LAYERS layers (0, 1, 2, 8, 14: the
  host-heavy ones): where inside a layer the device waits for the host (its own cost: ~25 us of host a stamp);
- WD1_RTL runs under the real-time profiler without op patching (program records only: per chip start / end / cores),
  the same marks and stamps: per-interval busy and the gaps between programs where the device has a backlog;
- WD1_PROF runs under the real-time profiler (calls=True: every outermost ttnn call's id range, op, shape, section)
  with an extra callback for every program record (chip, start, end, core count), the same marks and stamps. From it:
  the ladder's device ms (testing/profiler kernel sum, slowest chip), the union-busy per chip and per stamp interval,
  the gaps between programs, the per-call rows.
WD1_ENTRY (WD.2): harness (default: ids_from_input + run_chunk, the ladder's harness clock) and / or serving
(runtime.prefill_packed without acks: the serving entry, where IDS_READ_ASYNC / HOST_SETUP_CPP act; packed cases
only); a serving cell's key ends in ``|serving``.
Raw records -> WD1_OUT (json.gz, default /scratch/$USER/wd1/wd1.json.gz); the analysis is offline
(tests/perf/wd1_tables.py -> results/WD.1_report.md).

    BRINGUP_CHUNK=8192 <PL.5's packed switches> WD1_POS=131072,1024000 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_chunk_time.py
"""

from __future__ import annotations

import gzip
import importlib
import json
import os
import statistics
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "WD1_POS",
    "WD1_CASES",
    "WD1_KINDS",
    "WD1_RUNS",
    "WD1_PROF",
    "WD1_FINE",
    "WD1_RTL",
    "WD1_FINE_LAYERS",
    "WD1_OUT",
    "WD1_ENTRY",
)
BATCH_POS_VARS = ("WD1_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096
REPLAY = 128


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def _opid() -> int:
    import ttnn

    return int(ttnn._ttnn.get_device_operation_id())


class StampSet:
    """Named device-clock stamps of one chunk: (name, host ms from t0, slot, op id before, op id after)."""

    def __init__(self, st):
        self.st, self.on, self.rows, self.t0 = st, False, [], 0.0
        self.fine, self.layer = False, None

    def start(self, t0: float, fine: bool = False) -> None:
        self.rows, self.t0, self.on, self.fine, self.layer = [], t0, True, fine, None

    def __call__(self, name: str) -> None:
        if not self.on:
            return
        a = _opid()
        t = (time.perf_counter() - self.t0) * 1e3
        slot = self.st("compute")
        self.rows.append((name, t, slot, a, _opid()))


class Records:
    """A real-time profiler callback keeping every program record: (runtime id, device id, cores, start ns, end ns)."""

    def __init__(self):
        self.recs = []

    def __call__(self, batch_):
        for r in batch_.records:
            f = float(r.frequency)
            if f <= 0 or r.end_timestamp <= r.start_timestamp:
                continue
            self.recs.append(
                (
                    int(r.runtime_id),
                    int(r.chip_id),
                    int(getattr(r, "core_count", 0) or 0),
                    round(r.start_timestamp / f, 1),
                    round(r.end_timestamp / f, 1),
                )
            )


class Cell:
    def __init__(self, runtime, kv, mesh, layers, case, h, text, resumed, entry="harness"):
        from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
        from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk

        self.runtime, self.mesh, self.layers, self.h, self.text = runtime, mesh, layers, h, text
        self.case, self.resumed = case, resumed
        self.kv, self.entry = kv, entry
        assert entry == "harness" or case != "single", "WD1_ENTRY=serving: packed cases only"
        self.lens = (CHUNK,) if case == "single" else L.CASES[case]
        self.make = (
            (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
            if case == "4x2k"
            else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
        )
        self.states = [runtime.state(kv, k) for k in range(len(self.lens))]
        self.it = 0


def _run(cell, prev: bool, mode: str, tr=None, ss: StampSet | None = None, cores=None) -> dict:
    """One chunk. mode plain | inst | fine (inst + a stamp at every section signpost of FINE layers) | rtl (inst + the
    real-time profiler, no op patching: program records only) | prof (inst + the real-time profiler with every call)."""
    import ttnn

    Marks = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_host_idle_map").Marks
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, Segment

    model, lens, n = cell.runtime.model, cell.lens, len(cell.lens)
    if cell.case == "single":
        s = cell.h - (CHUNK if prev else 0)
        w = s + REPLAY if (cell.resumed and not prev) else None
        desc = ChunkDescriptor.single(CHUNK, 0, s, s + CHUNK, w)
        ids, sts, inp = cell.text[s : s + CHUNK].long(), [cell.states[0]], None
    else:
        order = [(k + cell.it) % n for k in range(n)]
        segs, lane_ids, sts = [], [], []
        for k in order:
            s = cell.h - (lens[k] if prev else 0)
            w = s + REPLAY if (cell.resumed and not prev) else None
            segs.append(Segment(k, s, s + lens[k], w))
            lane_ids.append(cell.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
            sts.append(cell.states[k])
        desc = cell.make(segs)
        inp = PD.make_input(cell.mesh, desc, lane_ids)  # (the engine's H2D: before the clock)
    model.sync()
    timed = not prev and mode != "plain"
    m = Marks() if timed else None
    prof = mode in ("prof", "rtl") and not prev
    h_rt = None
    if prof:
        cores.recs.clear()
        h_rt = ttnn.device.RegisterProgramRealtimeProfilerCallback(cores)  # (program records with core counts)
        profiler.enable(cell.mesh, rt=True, calls=mode == "prof")
        profiler.set_layer(None)
        profiler.signpost("chunk")
    out = {}
    t0 = time.perf_counter()
    if timed:
        m.t0 = t0
        tr.start(m)
        ss.start(t0, fine=mode == "fine")
        ss("begin")
    try:
        if cell.entry == "serving" and not prev:  # (WD.2: the serving entry, no acks; the previous chunk stays harness)
            cell.runtime.prefill_packed(inp, cell.kv, desc, acks=False)
        else:
            if inp is not None:
                ids = PD.ids_from_input(cell.mesh, inp, desc)
            PD.run_chunk(model, desc, ids, sts, cell.layers, last=False, inp=inp)
        out["host"] = (time.perf_counter() - t0) * 1e3
        if timed:
            ss("end")
            tr.mark("sync")
        model.sync()
        out["wall"] = (time.perf_counter() - t0) * 1e3
        if timed:
            m("done")
            ss.on = False
            tr.stop()
            out["marks"] = [(a, round(b, 4), c) for a, b, c in m.rows]
            out["jobs"] = [{k: v for k, v in j.items()} for j in tr.jobs]
            tr.jobs = []
            out["stamps"] = [(a, round(b, 4), c, d, e) for a, b, c, d, e in ss.rows]
            clocks = ss.st.read()
            slots = [r[2] for r in ss.rows]
            out["clk"] = [[int(c[i]) for i in slots] for c in clocks]
        if prof:
            from models.demos.deepseek_v41_flash_d_p.tests.packed.ladder_common import _device

            p = profiler._P
            for c in p["calls"]:
                c["wd_ids"] = tuple(c.get("ids", (0, 0)))
            profiler.signpost("end")
            profiler.finish_rt()  # (syncs and waits for the last records)
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(h_rt)
            h_rt = None
            pr = profiler.result()
            out["device_ladder"] = _device(pr)  # (the ladder's number: kernel sum, slowest chip)
            out["dev_to_chip"] = {str(k): v for k, v in pr["dev_to_chip"].items()}
            out["calls"] = (
                []
                if mode == "rtl"
                else [
                    (
                        c.get("op"),
                        (c.get("shape") or "")[:160],
                        c.get("key"),
                        c.get("layer"),
                        list(c["wd_ids"]),
                        round(c.get("host_ns", 0.0) / 1e3, 1),
                    )
                    for c in pr["calls"]
                ]
            )
            out["sections"] = {k: round(v / 1e6, 4) for k, v in pr["kernel_ns"].items()}
            lo, hi, span = p["markers"][0][0], p["rt_end"], profiler.RT_ID_SPAN
            full = lambda rid: lo + (rid - lo) % span  # noqa: E731 (profiler.unwrap_ids)
            out["recs"] = [
                (full(r[0]),) + tuple(r[1:]) for r in cores.recs if full(r[0]) < hi
            ]  # (id, dev, cores, ns, ns)
    finally:
        if timed:
            ss.on = False
            tr.stop()
        if h_rt is not None:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(h_rt)
        if prof:
            profiler.disable()
        if inp is not None:
            ttnn.deallocate(inp)
    if not prev:
        cell.it += 1
    return out


def _measure(cell, mesh, tr, ss, cores, n_runs: int, n_prof: int, n_fine: int, n_rtl: int) -> dict:
    def one():
        _run(cell, True, "plain")
        return round(_run(cell, False, "plain")["wall"], 1)

    wu = warm_up(mesh, one)
    _run(cell, True, "plain")
    _run(cell, False, "inst", tr, ss)  # (the stamps' programs and the wrappers once)
    e0 = cache_entries(mesh)
    res = {"warm": wu.get("warm"), "plain": [], "plain_host": [], "inst": [], "fine": [], "rtl": [], "prof": []}
    for _ in range(n_runs):
        _run(cell, True, "plain")
        r = _run(cell, False, "plain")
        res["plain"].append(round(r["wall"], 3))
        res["plain_host"].append(round(r["host"], 3))
        _run(cell, True, "plain")
        res["inst"].append(_run(cell, False, "inst", tr, ss))
    for _ in range(n_fine):
        _run(cell, True, "plain")
        res["fine"].append(_run(cell, False, "fine", tr, ss))
    e1 = cache_entries(mesh)
    for _ in range(n_rtl):
        _run(cell, True, "plain")
        res["rtl"].append(_run(cell, False, "rtl", tr, ss, cores))
    for _ in range(n_prof):
        _run(cell, True, "plain")
        res["prof"].append(_run(cell, False, "prof", tr, ss, cores))
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    return res


def _quick(res: dict, ghz: float) -> str:
    """One line: plain / instrumented walls, the ladder's device ms, the stamps' device span (worst chip)."""
    med = lambda xs: statistics.median(xs) if xs else 0.0  # noqa: E731
    spans = []
    for r in res["inst"]:
        names = [s[0] for s in r["stamps"]]
        b, e = names.index("begin"), names.index("end")
        spans.append(max((c[e] - c[b]) / ghz / 1e6 for c in r["clk"]))
    dev = med([p["device_ladder"] for p in res["prof"]])
    return (
        f"plain {med(res['plain']):.1f} (host {med(res['plain_host']):.1f}) inst "
        f"{med([r['wall'] for r in res['inst']]):.1f} ladder device {dev:.2f} stamp span {med(spans):.2f} "
        f"builds {res['builds']}"
    )


@pytest.mark.timeout(4 * 3600)
def test_wd1_chunk_time(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

    L = importlib.reload(L)
    HI = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_host_idle_map")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cases = _env_list("WD1_CASES", ["4x2k", "8x1k", "1x8k", "single"])
    kinds = _env_list("WD1_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("WD1_POS", ["131072", "1024000"])]
    n_runs = int(os.environ.get("WD1_RUNS", "7"))
    n_prof = int(os.environ.get("WD1_PROF", "1"))
    n_fine = int(os.environ.get("WD1_FINE", "3"))
    n_rtl = int(os.environ.get("WD1_RTL", "2"))
    fine_layers = {int(x) for x in _env_list("WD1_FINE_LAYERS", ["0", "1", "2", "8", "14"])}
    entries = _env_list("WD1_ENTRY", ["harness"])
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) if c in L.CASES else 1 for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    saved_state = model.state
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    st = gather_hide.stamps(mesh_device)
    assert st is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, st)
    ss = StampSet(st)
    cores = Records()

    tr = HI.Tracker()
    undo = []

    def wrap(name, label):
        orig = getattr(model, name)
        undo.append((name, model.__dict__.get(name)))

        def fn(*a, **k):
            ss(label(a))
            return orig(*a, **k)

        setattr(model, name, fn)

    wrap("embed", lambda a: "embed")

    def layer_label(a):
        ss.layer = int(a[0])
        return f"L{int(a[0])}"

    wrap("layer", layer_label)
    o_sign = profiler.signpost

    def signpost(name):  # (fine mode: a stamp before every section of the FINE layers)
        if ss.on and ss.fine and ss.layer in fine_layers:
            ss(f"L{ss.layer}:{name}")
        return o_sign(name)

    monkeypatch.setattr(profiler, "signpost", signpost)
    out = os.environ.get("WD1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/wd1/wd1.json.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "runs": n_runs,
            "prof": n_prof,
            "fine": n_fine,
            "rtl": n_rtl,
            "fine_layers": sorted(fine_layers),
            "ghz": ghz,
            "device_ids": [int(d) for d in mesh_device.get_device_ids()],
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
        }
    }

    def dump():
        with gzip.open(out, "wt") as f:
            json.dump(report, f, default=str)

    t_all = time.time()
    try:
        HI._instrument(model, tr, type(runtime.state(kv, 0)))
        for h in pos:
            for case in cases:
                for kind, entry in [(k, e) for k in kinds for e in entries if e == "harness" or case != "single"]:
                    cell = Cell(runtime, kv, mesh_device, layers, case, h, text, kind == "resumed", entry)
                    with ExitStack() as es:
                        if case == "single":
                            es.enter_context(packed("off"))
                        else:
                            es.enter_context(packed("on"))
                            es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                        res = _measure(cell, mesh_device, tr, ss, cores, n_runs, n_prof, n_fine, n_rtl)
                    key = f"{case}|{kind}|{h}" + ("" if entry == "harness" else f"|{entry}")
                    report[key] = res
                    print(f"WD1 {key}: {_quick(res, ghz)}", flush=True)
                    dump()
    finally:
        tr.restore()
        for name, had in reversed(undo):
            if had is not None:
                setattr(model, name, had)
            else:
                try:
                    delattr(model, name)
                except AttributeError:
                    pass
        model.state = saved_state
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"WD1 report -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("wd1_out", out)

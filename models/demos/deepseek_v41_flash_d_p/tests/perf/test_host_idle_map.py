# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P.78 / X.10 / HP.1: where the device idles in a steady chunk, charged to the host segment that exposed it.

HP.1 (OWNER 2026-11-28, after the C++ ports): the host idle map of a steady 8192 chunk, two cases (IDLE_CASES,
default both), at history IDLE_POS (default 145408), the executed layer stack (layers 0-20 under DECODER_SKIP=decode):

  single8192  one request: its real previous chunk (untimed) then the timed chunk at IDLE_POS, slot 0, through the
              harness's single-request chunk (tt/packed_device.run_chunk under PACKED=off: note_tokens, begin_chunk,
              embed, the layers; the token ids on the host, as the single ladder).
  4x2k        the packed ladder's chunk (tests/packed/ladder_common.CASES["4x2k"], glued: tt/packed.GluedChunk, the
              gate's PACKED* settings): four 2048-token segments each at IDLE_POS in its own slot (0-3), the real
              previous chunk (each segment at IDLE_POS - 2048) untimed first, the segments' order rotating every run;
              the clock includes the ids readback of the engine input (packed_device.ids_from_input), as the ladder.

Every model call that makes up the chunk is wrapped (instance / class / module attributes, restored after): each entry
and return leaves a host mark (perf_counter ms from the chunk's start, and the device-operation id at that moment), so
the chunk is a sequence of host segments: ids_readback, begin_chunk, begin_packed, note_tokens, packed_table_prep
(PackedChunk build + bind), engram_submit (the engram jobs handed to the worker), packed_dev_ids, embed, L<k> (layer
k's own launches), engram_take_L<k> (take_engram_rows: concat / TP gather launches), engram_wait_L<k> (the main
thread blocked on layer k's engram job), engram_rows_L<k> (the launches right after that wait), history_prefetch
(the history / index-key prefetch launched at the first engram wait), end_packed, py (the caller's Python between the
wrapped calls), sync (from the last enqueue to the device sync's return: the chunk end).

Runs, after warm-up (testing/profile.warm_up): IDLE_RUNS (default 7) clean runs (program-cache misses refused), the
median one's marks; IDLE_RUNS pairs alternating "engram jobs done before the clock" (the wait subtracted) vs shipped
(engram's exposed host); one census run (every outermost ttnn op call timed: host ms in op calls per segment, the
rest of the segment's host ms is Python); IDLE_RT_RUNS (default 3) runs under the real-time profiler (no op patching),
the one with the smallest device span kept, that give every program's device time and the segment that launched it
(op id between the marks).

The map (DS41-309: the rt run's host is slowed by the profiler, so its gaps overstate the launch cost): the rt run's
device busy per segment (longest-span chip) replayed against the median clean run's marks: a segment's programs start
once the host reached the segment and the device finished the previous ones, and end no earlier than the segment's
last launch plus that program's time. Every modelled device-idle interval is charged to the host segment(s) the host
was in meanwhile (time overlap): host_idle_ms_<segment>; the part that overlapped an engram worker job also as
host_idle_while_job_ms_<segment>. The rt run's own gaps (charged to the segment whose program ended the gap) as
host_idle_rt_ms_<segment>. Where the host was AHEAD of the device in both runs (the device, busy only, had not
finished the earlier work when the host reached the segment), the rt run's gaps before the segment's programs cannot be
the host's: they stay in the replay as device-side gaps (dispatch, cross-chip waits between programs),
host_device_gap_ms (per segment in host_map). The profiler slows the device too (an rt span can exceed the clean
wall), so the gaps are scaled (_fit, host_device_gap_scale) until the replay ends at the clean wall; wall = modelled
busy + device-side gaps + host-induced idle (exact). host_idle_max_ms_<segment>: the replay with no device-side gap
(every gap the host's): the upper bound of what removing a segment's host time could save.

Records (core/metrics; <case> single8192 / 4x2k, <pos> p<IDLE_POS>): host_wall_ms_<case>_<pos> (clean median),
host_device_ms_<case>_<pos> (rt run, longest-span chip busy), host_exposed_ms_<case>_<pos>, host_idle_ms_<seg>_..,
host_idle_while_job_ms_<seg>_.., host_idle_rt_ms_<seg>_.., host_python_ms_<seg>_.., host_engram_exposed_ms_..,
host_map_<case>_<pos> (the whole table, a dict); a side record in <art>/idle_map/.

    <the gate's env> IDLE_POS=139264 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_host_idle_map.py -s
"""

from __future__ import annotations

import bisect
import importlib
import os
import re
import statistics
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, misses_allowed, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as _lc
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request)
_lc = importlib.reload(_lc)

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("IDLE_POS", "IDLE_RUNS", "IDLE_SWEEP", "IDLE_CASES", "IDLE_RT_RUNS", "IDLE_LEVERS", "IDLE_PROBE_CQ0")
BATCH_POS_VARS = ("IDLE_POS",)  # F288: the plan's model is loaded for the furthest point (core/batch.hints)
BATCH_LAYERS = "executed"  # F285: a performance measurement: the layers it executes, in the resident runner  # F279: per-run, not the model's configuration
LENS = _lc.CASES["4x2k"]
SHIFT = 4096  # (segment k reads the text from k x SHIFT: different stretches, as the packed ladder)


class Marks:
    """Host timestamps (ms from t0) and device-operation ids at named points of one chunk."""

    def __init__(self):
        import ttnn

        self._id = ttnn._ttnn.get_device_operation_id
        self.t0 = time.perf_counter()
        self.rows = []

    def __call__(self, name: str):
        self.rows.append((name, (time.perf_counter() - self.t0) * 1e3, int(self._id())))


def base(name: str) -> str:
    """A mark's segment label without its occurrence index (``L3#0`` -> ``L3``)."""
    return name.split("#")[0]


class Tracker:
    """The host segment the main thread is in: every wrapped call marks its label at entry and its caller's label (or
    ``after``'s) at return; marks carry an occurrence index (``label#n``) so a clean and a profiled run of the same
    chunk pair up segment by segment. ``cur``: the current label (the census keys op calls by it)."""

    def __init__(self):
        self.m = None
        self.stack = []
        self.count = {}
        self.cur = "py"
        self.undo = []
        self.after_begin = None  # (pre runs: wait for every engram job right after the chunk's begin; returns ms)
        self.excluded = 0.0
        self.jobs = []  # (the engram worker jobs of the tracked chunk)

    def start(self, m) -> None:
        self.m, self.stack, self.count, self.excluded = m, [], {}, 0.0
        self.mark("py")

    def stop(self) -> None:
        self.m = None
        self.cur = "py"

    def mark(self, label: str) -> None:
        self.cur = label
        if self.m is not None:
            n = self.count.get(label, 0)
            self.count[label] = n + 1
            self.m(f"{label}#{n}")

    def wrap(self, obj, attr: str, label, after=None, begin: bool = False, kind: str = "instance") -> None:
        """``label``: str or f(args) -> str; ``after(args, parent)`` -> the label resumed at return; ``begin``: the
        chunk's top-level begin (pre runs wait for the engram jobs after it); ``kind``: instance / class / module."""
        if not hasattr(obj, attr):
            return
        f = getattr(obj, attr) if kind != "class" else obj.__dict__.get(attr, getattr(obj, attr))
        me = self

        def g(*a, **k):
            lab = label if isinstance(label, str) else label(a[1:] if kind == "class" else a)
            me.stack.append(lab)
            me.mark(lab)
            try:
                return f(*a, **k)
            finally:
                me.stack.pop()
                parent = me.stack[-1] if me.stack else "py"
                if begin and not me.stack and me.after_begin is not None:
                    me.excluded += me.after_begin()
                me.mark(after(a, parent) if after is not None else parent)

        g.__doc__ = getattr(f, "__doc__", None)
        had = attr in getattr(obj, "__dict__", {})
        setattr(obj, attr, g)
        self.undo.append((obj, attr, f, kind, had))

    def restore(self) -> None:
        for obj, attr, f, kind, had in reversed(self.undo):
            if kind == "instance" and not had:
                try:
                    delattr(obj, attr)
                except AttributeError:
                    setattr(obj, attr, f)
            else:
                setattr(obj, attr, f)
        self.undo.clear()


def _arg0(prefix: str):
    return lambda a: f"{prefix}{int(a[0])}" if a else f"{prefix}?"


def _instrument(model, tr: Tracker, state_cls) -> None:
    """Every call of the chunk (module docstring) and every engram worker job (timed on the current marks' clock,
    with the device-operation ids the main thread had launched at its start and end, and the job's phase ms)."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD

    tr.wrap(PD, "ids_from_input", "ids_readback", kind="module")
    tr.wrap(PD, "glued_dev_ids", "packed_dev_ids", kind="module")
    tr.wrap(PD.PackedChunk, "__init__", "packed_table_prep", kind="class")
    tr.wrap(PD.PackedChunk, "bind", "packed_table_prep", kind="class")
    tr.wrap(PD.PackedChunk, "prefetch", "history_prefetch", kind="class")
    tr.wrap(state_cls, "note_tokens", "note_tokens", kind="class")
    tr.wrap(model, "begin_packed", "begin_packed", begin=True)
    tr.wrap(model, "begin_chunk", "begin_chunk", begin=True)
    for name in ("_begin_engram_async", "_begin_engram_glued", "_begin_engram_packed", "_submit_pending"):
        tr.wrap(model, name, "engram_submit")
    tr.wrap(model, "prefetch_history", "history_prefetch")
    tr.wrap(model, "prefetch_index_keys", "history_prefetch")
    tr.wrap(model, "embed", "embed")
    tr.wrap(model, "layer", _arg0("L"))
    tr.wrap(model, "take_engram_rows", _arg0("engram_take_L"))
    tr.wrap(
        model,
        "_wait_job",
        _arg0("engram_wait_L"),
        after=lambda a, parent: f"engram_rows_L{int(a[0])}" if parent.startswith("engram_take") else parent,
    )
    tr.wrap(model, "end_packed", "end_packed")
    gid = ttnn._ttnn.get_device_operation_id
    for layer, rows in model.engram.items():
        for name in ("fill", "fill_tp", "fill_tp_glued"):
            if not hasattr(rows, name):
                continue
            orig = getattr(rows, name)

            def wrapped(*a, _orig=orig, _layer=layer, **k):
                m = tr.m
                t0, i0 = time.perf_counter(), int(gid())
                times = _orig(*a, **k)
                if m is not None:
                    tr.jobs.append(
                        {
                            "layer": _layer,
                            "t0": (t0 - m.t0) * 1e3,
                            "t1": (time.perf_counter() - m.t0) * 1e3,
                            "id0": i0,
                            "id1": int(gid()),
                            "times": dict(times) if isinstance(times, dict) else {},
                        }
                    )
                return times

            tr.undo.append((rows, name, orig, "instance", name in rows.__dict__))
            setattr(rows, name, wrapped)


def _gaps(recs: dict, marks: list, dev_to_chip: dict) -> dict:
    """Per chip: span, busy, the idle gaps charged to the host segment whose ids launched the program after the gap,
    and per segment (unique mark name) the device busy of its programs and the time of its last program."""
    ids_at = [m[2] for m in marks]
    names = [m[0] for m in marks]
    per_chip = {}
    for rid, chips in recs.items():
        for d, e in chips.items():
            per_chip.setdefault(dev_to_chip.get(int(d), int(d)), []).append((e[1], e[2], rid))
    out = {}
    for c, progs in per_chip.items():
        progs.sort()
        first, end, busy = progs[0][0], progs[0][0], 0.0
        gaps, seg_busy, seg_last = {}, {}, {}
        for st, en, rid in progs:
            k = bisect.bisect_right(ids_at, rid) - 1
            seg = names[k] if k >= 0 else "before"
            seg_busy[seg] = seg_busy.get(seg, 0.0) + max(0.0, en - max(st, end))
            if rid >= seg_last.get(seg, (-1, 0))[0]:
                seg_last[seg] = (rid, en - st)
            if st > end:
                gaps[seg] = gaps.get(seg, 0.0) + (st - end)
                busy += en - st
            else:
                busy += max(0.0, en - end)
            end = max(end, en)
        out[c] = {
            "span_ms": (end - first) / 1e6,
            "busy_ms": busy / 1e6,
            "gaps_ms": {k: v / 1e6 for k, v in gaps.items()},
            "seg_busy": {k: v / 1e6 for k, v in seg_busy.items()},
            "seg_last": {k: v[1] / 1e6 for k, v in seg_last.items()},
        }
    return out


def _ahead(g: dict, rows: list) -> set:
    """The segments (unique mark names) of a run whose host marks ``rows`` were AHEAD of the device: the device, with
    the segments' busy only (a lower bound of its progress: no gap), had not finished the earlier segments' work when
    the host reached the segment. There the segment's own device gaps cannot be the host's: they are device-side
    (dispatch, cross-chip waits between programs)."""
    t = [(n, ms) for n, ms, _ in rows]
    out, dev = set(), None
    for (a, ta), (_, tb) in zip(t, t[1:]):
        busy = g["seg_busy"].get(a, 0.0)
        if busy <= 0.0:
            continue
        if dev is None:
            dev = ta
        if dev >= ta:
            out.add(a)
        dev = max(max(dev, ta) + busy, tb + g["seg_last"].get(a, 0.0))
    return out


def _replay(g: dict, clean_rows: list, jobs: list, rt_ahead: set, scale: float = 1.0) -> dict:
    """The rt run's device work per segment replayed against a clean run's host marks (module docstring). A segment
    where the host was ahead of the device in both runs (``rt_ahead``: the rt run's, _ahead) keeps the rt run's own
    gaps before its programs as device-side gaps (not the host's: "devgap"). Returns {"idle": {label: ms} (device
    idle while the host was behind), "idle_job", "devgap": {label: ms}, "device_end", "busy", "wall"}."""
    t = [(n, ms) for n, ms, _ in clean_rows]
    segs = [(a, ta, tb) for (a, ta), (_, tb) in zip(t, t[1:])]
    done = t[-1][1]
    idle, idle_job, devgap = {}, {}, {}
    spans = [(j["t0"], j["t1"]) for j in jobs]

    def charge(a: float, b: float) -> None:
        for name, ta, tb in segs:
            lo, hi = max(a, ta), min(b, tb)
            if hi <= lo:
                continue
            lab = base(name)
            idle[lab] = idle.get(lab, 0.0) + (hi - lo)
            job = 0.0
            for j0, j1 in spans:
                job += max(0.0, min(hi, j1) - max(lo, j0))
            if job:
                idle_job[lab] = idle_job.get(lab, 0.0) + min(job, hi - lo)

    dev, busy_sum = None, 0.0
    for name, ta, tb in segs:
        busy = g["seg_busy"].get(name, 0.0)
        if busy <= 0.0:
            continue
        if dev is None:  # (the device is idle from the clock's start until the first launch)
            dev = 0.0
        dg = 0.0
        if dev >= ta and name in rt_ahead:  # host ahead in both runs: the segment's rt gaps are device-side
            dg = g["gaps_ms"].get(name, 0.0) * scale
            if dg:
                devgap[base(name)] = devgap.get(base(name), 0.0) + dg
        start = max(dev, ta)
        if start > dev:
            charge(dev, start)
        end = max(start + busy + dg, tb + g["seg_last"].get(name, 0.0))
        gap = end - start - busy - dg
        if gap > 0:  # (the device finished early and waited for this segment's last launch)
            lab = base(name)
            idle[lab] = idle.get(lab, 0.0) + gap
            job = sum(max(0.0, min(end, j1) - max(end - gap, j0)) for j0, j1 in spans)
            if job:
                idle_job[lab] = idle_job.get(lab, 0.0) + min(job, gap)
        busy_sum += busy
        dev = end
    dev = dev or 0.0
    if done > dev:
        charge(dev, done)
    return {"idle": idle, "idle_job": idle_job, "devgap": devgap, "device_end": dev, "busy": busy_sum, "wall": done}


def _fit(g: dict, clean_rows: list, jobs: list, rt_ahead: set) -> tuple:
    """The replay whose device-side gaps are scaled (factor in [0, 1]) so the modelled device ends no later than the
    clean run's wall: the rt run's device is slowed by the profiler too (its span can exceed the clean wall), so its
    gaps are an upper bound; scale 1 when they already fit. Returns (replay, scale, the replay with no device-side gap:
    every gap then counts as the host's, the upper bound of the host-induced idle)."""
    wall = clean_rows[-1][1]
    rp = _replay(g, clean_rows, jobs, rt_ahead, 1.0)
    lo, hi, f = 0.0, 1.0, 1.0
    if rp["device_end"] > wall + 1e-6:
        for _ in range(30):  # (device_end grows with the scale)
            f = (lo + hi) / 2
            if _replay(g, clean_rows, jobs, rt_ahead, f)["device_end"] > wall:
                hi = f
            else:
                lo = f
        f = lo
        rp = _replay(g, clean_rows, jobs, rt_ahead, f)
    return rp, f, _replay(g, clean_rows, jobs, rt_ahead, 0.0)


WORKER = "engram_worker"  # (census: op calls made on another thread than the main one: the engram jobs' uploads)


def _census(one_run, tr: Tracker):
    """One run with every outermost FastOperation call timed on the host, keyed by the tracker's segment label (calls
    from another thread, the engram worker's uploads, under WORKER: they are not the main thread's segment)."""
    import threading

    import ttnn.decorators as D

    out, local = {}, threading.local()
    main = threading.get_ident()
    orig = D.FastOperation.__call__

    def call(self, *args, **kwargs):
        if getattr(local, "depth", 0):
            return orig(self, *args, **kwargs)
        local.depth = 1
        t0 = time.perf_counter()
        lab = tr.cur if threading.get_ident() == main else WORKER
        try:
            return orig(self, *args, **kwargs)
        finally:
            local.depth = 0
            if tr.m is not None:
                out.setdefault(lab, []).append((self.python_fully_qualified_name, (time.perf_counter() - t0) * 1e3))

    D.FastOperation.__call__ = call
    try:
        one_run()
    finally:
        D.FastOperation.__call__ = orig
    return out


def _check_tp_rows(model, mesh, tokens):
    """Every engram layer: fill_tp + the TP gather into a fresh buffer vs fill (the replicated rows), every chip."""
    import torch

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl
    from models.demos.deepseek_v41_flash_d_p.tt.common import TP_AXIS

    model.sync()
    for i, rows in model.engram.items():
        tail = rows.new_tail()
        ids = tokens.reshape(-1).clone()
        a = rows.allocate(ids.numel())
        rows.fill(a, ids, tail)
        b = rows.allocate_tp(ids.numel())
        rows.fill_tp(b, ids, tail, threads=model._hide_threads)
        full = ttnn.allocate_tensor_on_device(a.shape, a.dtype, a.layout, mesh, ttnn.DRAM_MEMORY_CONFIG)
        ccl.all_gather(b, 2, TP_AXIS, out=full)
        model.sync()
        da, df = ttnn.get_device_tensors(a), ttnn.get_device_tensors(full)
        same = [torch.equal(ttnn.to_torch(x), ttnn.to_torch(y)) for x, y in zip(da, df)]
        print(f"[P.78] layer {i}: TP-sharded rows gathered == replicated rows on {sum(same)} / {len(same)} chips")
        assert all(same), f"layer {i}: chips {[k for k, v in enumerate(same) if not v]} differ"
        for t in (a, b, full):
            ttnn.deallocate(t)


def _free_states(runtime, kv):
    import ttnn

    for key in [k for k in runtime._states if k[0] == id(kv)]:
        try:
            runtime._states.pop(key).free()
        except Exception as e:  # noqa: BLE001
            print(f"state free: {e}")
    for t in kv.contract.by_config.values():
        if t.is_allocated():
            ttnn.deallocate(t)


def _key(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", label)


def _runner(case: str, runtime, kv, mesh, layers, text, chunk: int, tr: Tracker):
    """run(p, prev, rot, m=None) -> wall ms of one chunk of ``case`` at history p (module docstring); the engine
    input (packed) is made before the clock; ``m`` (Marks) times the chunk through the tracker."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    model = runtime.model
    n = len(LENS)
    states = [runtime.state(kv, k) for k in range(n)]

    def run(p: int, prev: bool, rot: int, m: Marks | None = None) -> float:
        if case == "single8192":
            s = p - (chunk if prev else 0)
            desc = ChunkDescriptor.single(chunk, 0, s, s + chunk)
            ids, sts, inp = text[s : s + chunk].long(), [states[0]], None
        else:
            order = [(k + rot) % n for k in range(n)]
            segs, lane_ids, sts = [], [], []
            for k in order:
                s = p - (LENS[k] if prev else 0)
                segs.append(Segment(k, s, s + LENS[k], None))
                lane_ids.append(text[k * SHIFT + s : k * SHIFT + s + LENS[k]].long())
                sts.append(states[k])
            desc = GluedChunk(chunk, tuple(segs))
            inp = PD.make_input(mesh, desc, lane_ids)  # (the engine's H2D: before the clock)
        model.sync()
        track = m is not None  # (an untracked chunk: the untimed previous one)
        m = m or Marks()
        m.t0 = time.perf_counter()
        if track:
            tr.start(m)
        try:
            if inp is not None:
                ids = PD.ids_from_input(mesh, inp, desc)
            PD.run_chunk(model, desc, ids, sts, layers, last=False, inp=inp)
            tr.mark("sync")
            model.sync()
            m("done")
        finally:
            tr.stop()
            if inp is not None:
                ttnn.deallocate(inp)
        return m.rows[-1][1] - (tr.excluded if track else 0.0)

    return run


def _job_ms(m) -> dict:
    """Per engram job of a run: host span (t1 - t0) and its phases, keyed L<layer>."""
    out = {}
    for j in m.jobs:
        out[f"L{j['layer']}"] = {"span": j["t1"] - j["t0"], **{k: v for k, v in j["times"].items()}}
    return out


def _lever_ab(lever: str, one_run, tag: str, n_runs: int) -> None:
    """EH.1: ``lever`` (a setting read per call: ENGRAM_GLUED_ONECALL, ENGRAM_SINGLE_PIECES) off vs on in this load:
    one warm run of each value first (the single path's pieces add a concat program), then n_runs rounds alternating
    the values, each a shipped run and an engram-before run (X.10). Records per value the median wall, the engram
    before wall, the engram exposed (their difference) and every engram job's host span and phases."""
    from models.demos.deepseek_v41_flash_d_p.tests.packed.packed_common import switch

    vals = ("off", "on")
    for v in vals:
        with switch(lever, v):
            one_run()
            one_run(pre=True)
    walls, pre, jobs = {v: [] for v in vals}, {v: [] for v in vals}, {v: [] for v in vals}
    for _ in range(n_runs):
        for v in vals:
            with switch(lever, v):
                m = one_run()
                walls[v].append(m.wall)
                jobs[v].append(_job_ms(m))
                pre[v].append(one_run(pre=True).wall)
    for v in vals:
        w_, pw_ = statistics.median(walls[v]), statistics.median(pre[v])
        metrics.record(f"host_lever_{lever}_{v}_wall_ms_{tag}", round(w_, 2))
        metrics.record(f"host_lever_{lever}_{v}_pre_wall_ms_{tag}", round(pw_, 2))
        metrics.record(f"host_lever_{lever}_{v}_exposed_ms_{tag}", round(w_ - pw_, 2))
        metrics.record(f"host_lever_{lever}_{v}_walls_{tag}", [round(x, 2) for x in walls[v]])
        per = {}
        for r in jobs[v]:
            for lay, ph in r.items():
                for k, x in ph.items():
                    per.setdefault((lay, k), []).append(x)
        js = {f"{lay}_{k}": round(statistics.median(xs), 3) for (lay, k), xs in sorted(per.items())}
        metrics.record(f"host_lever_{lever}_{v}_jobs_{tag}", js)
        print(
            f"[EH.1] {tag} {lever}={v}: wall {w_:.2f} ms (walls {[round(x, 1) for x in walls[v]]}), engram before "
            f"{pw_:.2f}, engram exposed {w_ - pw_:.2f}; jobs (median) {js}",
            flush=True,
        )


def _probe_cq0(tag: str, g_ship: dict, best, run, model, mesh, jobs, rot, p: int, tr) -> None:
    """EH.1 PROBE (diagnostic only, never shipped): the CQ-0 hypothesis of HP.1 / HP.2 (the device-side gaps at L2 /
    L3 / L8 are the engram uploads sharing CQ 0 with the layers). The same steady chunk under the real-time profiler
    with every engram job (hash, gather and its upload on CQ 0) done right after the chunk's begin, before any layer
    is launched (the X.10 engram-before run); IDLE_RT_RUNS runs, the smallest device span kept, against the shipped rt
    run kept above. Records per segment the rt run's device gaps (longest-span chip) of both:
    host_probe_cq0_gap_ms_<seg>_<ship|pre>_<tag>, and the totals over the layers (L<k> segments)."""
    n = int(os.environ.get("IDLE_RT_RUNS", "3"))

    def wait():
        t0 = time.perf_counter()
        model.wait_engram()
        return (time.perf_counter() - t0) * 1e3

    keep = None
    for _ in range(n):
        run(p, True, rot[0])
        jobs.clear()
        profiler.enable(mesh, rt=True)
        tr.after_begin = wait
        try:
            mr_ = Marks()
            w_ = run(p, False, rot[0], mr_)
            rot[0] += 1
            profiler.finish_rt()
            pr = profiler._P
            g_ = _gaps(pr["rt_records"], mr_.rows, pr["dev_to_chip"])
        finally:
            tr.after_begin = None
            profiler.disable()
        c_ = max(g_, key=lambda c: g_[c]["span_ms"])
        if keep is None or g_[c_]["span_ms"] < keep[0]["span_ms"]:
            keep = (g_[c_], w_)
    g_pre, w_pre = keep

    def by_seg(g):
        out = {}
        for k, v in g["gaps_ms"].items():
            out[base(k)] = out.get(base(k), 0.0) + v
        return out

    ship, pre = by_seg(g_ship), by_seg(g_pre)
    layer_tot = {}
    for side, d in (("ship", ship), ("pre", pre)):
        for k, v in d.items():
            if v >= 0.01:
                metrics.record(f"host_probe_cq0_gap_ms_{_key(k)}_{side}_{tag}", round(v, 3))
        layer_tot[side] = sum(v for k, v in d.items() if re.fullmatch(r"L\d+", k))
        metrics.record(f"host_probe_cq0_layer_gaps_ms_{side}_{tag}", round(layer_tot[side], 3))
    metrics.record(f"host_probe_cq0_span_ms_ship_{tag}", round(g_ship["span_ms"], 2))
    metrics.record(f"host_probe_cq0_span_ms_pre_{tag}", round(g_pre["span_ms"], 2))
    labs = sorted(set(ship) | set(pre), key=lambda k: -max(ship.get(k, 0.0), pre.get(k, 0.0)))
    print(
        f"[EH.1] {tag} CQ-0 probe: rt span shipped {g_ship['span_ms']:.2f} / engram before {g_pre['span_ms']:.2f} ms; "
        f"device gaps inside the layers (L<k>) shipped {layer_tot['ship']:.2f} / before {layer_tot['pre']:.2f} ms",
        flush=True,
    )
    for k in labs[:16]:
        print(f"[EH.1] {tag} CQ-0 probe gap {k}: shipped {ship.get(k, 0.0):.3f} / before {pre.get(k, 0.0):.3f} ms")


def _measure(case: str, p: int, n_runs: int, runtime, kv, mesh, layers, text, chunk: int, tr: Tracker) -> dict:
    """One case at history p: walls, the engram A/B, the census, the rt run and the map; records the metrics."""
    model = runtime.model
    run = _runner(case, runtime, kv, mesh, layers, text, chunk, tr)
    jobs = tr.jobs
    rot = [0]
    tag = f"{case}_p{p}"

    def one_run(m=None, pre: bool = False) -> Marks:
        run(p, True, rot[0])  # the real previous chunk, untimed
        jobs.clear()
        m = m or Marks()
        tr.after_begin = None
        if pre:  # X.10: every engram job done right after the begin; the wait is taken off the wall

            def wait():
                t0 = time.perf_counter()
                model.wait_engram()
                return (time.perf_counter() - t0) * 1e3

            tr.after_begin = wait
        try:
            wall = run(p, False, rot[0], m)
        finally:
            tr.after_begin = None
        rot[0] += 1
        m.wall = wall
        m.jobs = list(jobs)
        return m

    w = warm_up(mesh, lambda: one_run().wall)
    print(f"[HP.1] {tag}: warm-up {len(w['walls'])} runs, warm {w.get('warm')}", flush=True)
    clean = []
    misses_allowed(mesh, False)
    try:
        for _ in range(n_runs):
            clean.append(one_run())
    finally:
        misses_allowed(mesh, True)
    walls = [c.wall for c in clean]
    med = sorted(range(n_runs), key=lambda k: walls[k])[n_runs // 2]
    m = clean[med]
    print(f"[HP.1] {tag} clean walls {[round(x, 1) for x in walls]} median {walls[med]:.2f} ms", flush=True)

    # X.10: engram's exposed host: the same chunk with its engram jobs done before the layers (wait off the wall),
    # alternating with the shipped runs so drift shows in both
    pw, sw = [], []
    for _ in range(n_runs):
        pw.append(one_run(pre=True).wall)
        sw.append(one_run().wall)
    eng = statistics.median(sw) - statistics.median(pw)
    print(
        f"[HP.1] {tag} engram jobs done before the layers: {[round(x, 1) for x in pw]} median "
        f"{statistics.median(pw):.2f} vs shipped {[round(x, 1) for x in sw]} median {statistics.median(sw):.2f}: "
        f"engram's exposed host {eng:.2f} ms",
        flush=True,
    )

    sweep = [x.split(":") for x in os.environ.get("IDLE_SWEEP", "").split(",") if x.strip()]
    if sweep and model._host_hide:  # (HOST_HIDE_DEFER, HOST_HIDE_THREADS) on this load
        keep = (model._hide_defer, model._hide_threads)
        res, pre_res = {}, {}
        for _ in range(2):
            for d, th in sweep:
                model._hide_defer, model._hide_threads = int(d), int(th)
                for _ in range(n_runs):  # (EH.1: alternating shipped / engram-before, as the X.10 pairs)
                    res.setdefault((d, th), []).append(one_run().wall)
                    pre_res.setdefault((d, th), []).append(one_run(pre=True).wall)
        for k, ws in res.items():
            w_, pw_ = statistics.median(ws), statistics.median(pre_res[k])
            print(
                f"[HP.1] {tag} sweep defer {k[0]} threads {k[1]}: median {w_:.2f} ms, engram before {pw_:.2f}, "
                f"engram exposed {w_ - pw_:.2f}"
            )
            metrics.record(f"host_sweep_wall_ms_d{k[0]}_t{k[1]}_{tag}", round(w_, 2))
            metrics.record(f"host_sweep_exposed_ms_d{k[0]}_t{k[1]}_{tag}", round(w_ - pw_, 2))
        model._hide_defer, model._hide_threads = keep

    levers = [x.strip() for x in os.environ.get("IDLE_LEVERS", "").split(",") if x.strip()]
    for lever in levers:  # EH.1: a call-time switch off vs on, alternating, in this load (_lever_ab)
        _lever_ab(lever, one_run, tag, n_runs)

    census = _census(lambda: one_run(), tr)

    # IDLE_RT_RUNS (default 3) rt runs, no op patching; the one with the smallest device span is kept (the profiler
    # sometimes slows a run's host and device far past the clean wall: its gaps would be the profiler's)
    best = None
    spans_rt = []
    for _ in range(int(os.environ.get("IDLE_RT_RUNS", "3"))):
        run(p, True, rot[0])
        jobs.clear()
        profiler.enable(mesh, rt=True)
        try:
            mr_ = Marks()
            w_ = run(p, False, rot[0], mr_)
            rot[0] += 1
            profiler.finish_rt()
            pr = profiler._P
            g_ = _gaps(pr["rt_records"], mr_.rows, pr["dev_to_chip"])
        finally:
            profiler.disable()
        c_ = max(g_, key=lambda c: g_[c]["span_ms"])
        spans_rt.append((round(g_[c_]["span_ms"], 2), round(w_, 2)))
        if best is None or g_[c_]["span_ms"] < best[0][best[1]]["span_ms"]:
            best = (g_, c_, mr_, w_, list(jobs))
    g, crit, mr, wall_rt, rt_jobs = best
    if os.environ.get("IDLE_PROBE_CQ0"):  # EH.1 probe (diagnostic, never shipped): the engram uploads before the layers
        _probe_cq0(tag, g[crit], best, run, model, mesh, jobs, rot, p, tr)
    gc = g[crit]
    device = max(g[c]["busy_ms"] for c in g)
    rp, fit, rp0 = _fit(gc, m.rows, m.jobs, _ahead(gc, mr.rows))
    span = gc["span_ms"]
    print(f"[HP.1] {tag} rt runs (span, wall) {spans_rt}: kept span {span:.2f}", flush=True)

    # per segment: host ms (clean median run), in op calls (census), Python, device busy launched, idle (replay / rt)
    host = {}
    t = [(n, ms) for n, ms, _ in m.rows]
    for (a, ta), (_, tb) in zip(t, t[1:]):
        host[base(a)] = host.get(base(a), 0.0) + (tb - ta)
    ops = {lab: sum(ms for _, ms in rows) for lab, rows in census.items()}
    top_ops = {}
    for lab, rows in census.items():
        agg = {}
        for n_, ms_ in rows:
            a_ = agg.setdefault(n_.replace("ttnn.", ""), [0, 0.0])
            a_[0] += 1
            a_[1] += ms_
        top_ops[lab] = [(k, c, round(v, 3)) for k, (c, v) in sorted(agg.items(), key=lambda x: -x[1][1])[:4]]
    dbusy, rt_idle = {}, {}
    for k, v in gc["seg_busy"].items():
        dbusy[base(k)] = dbusy.get(base(k), 0.0) + v
    for k, v in gc["gaps_ms"].items():
        rt_idle[base(k)] = rt_idle.get(base(k), 0.0) + v
    labels = sorted(
        set(host) | set(rp["idle"]) | set(rp0["idle"]) | set(dbusy), key=lambda k: (-rp["idle"].get(k, 0.0), k)
    )
    table = {}
    for lab in labels:
        h = host.get(lab, 0.0)
        o = ops.get(lab, 0.0)
        table[lab] = {
            "idle_ms": round(rp["idle"].get(lab, 0.0), 3),
            "idle_while_job_ms": round(rp["idle_job"].get(lab, 0.0), 3),
            "idle_rt_ms": round(rt_idle.get(lab, 0.0), 3),
            "devgap_ms": round(rp["devgap"].get(lab, 0.0), 3),
            "idle_max_ms": round(rp0["idle"].get(lab, 0.0), 3),
            "host_ms": round(h, 3),
            "ops_ms": round(o, 3),
            "python_ms": round(max(0.0, h - o), 3),
            "op_calls": len(census.get(lab, [])),
            "device_busy_ms": round(dbusy.get(lab, 0.0), 3),
            "top_ops": top_ops.get(lab, []),
        }
    wall = walls[med]
    _lc.record(f"host_wall_ms_{tag}", round(wall, 2))
    _lc.record(f"host_device_ms_{tag}", round(device, 2))
    _lc.record(f"host_exposed_ms_{tag}", round(wall - device, 2))
    metrics.record(f"host_clean_walls_{tag}", [round(x, 2) for x in walls])
    metrics.record(f"host_rt_span_ms_{tag}", round(span, 2))
    metrics.record(f"host_device_gap_ms_{tag}", round(sum(rp["devgap"].values()), 2))
    metrics.record(f"host_idle_total_ms_{tag}", round(sum(rp["idle"].values()), 2))
    metrics.record(f"host_rt_runs_{tag}", spans_rt)
    # (> 0: the replay's device ran past the clean wall: the kept rt run's gaps still overstate the clean run's)
    metrics.record(f"host_replay_overshoot_ms_{tag}", round(rp["device_end"] - wall, 2))
    metrics.record(f"host_device_gap_scale_{tag}", round(fit, 4))  # (_fit: 1 = the rt gaps as measured)
    metrics.record(f"host_rt_wall_ms_{tag}", round(wall_rt, 2))
    metrics.record(f"host_engram_exposed_ms_{tag}", round(eng, 2))
    metrics.record(f"host_replay_busy_ms_{tag}", round(rp["busy"], 2))
    for lab, r in table.items():
        k = _key(lab)
        metrics.record(f"host_idle_ms_{k}_{tag}", r["idle_ms"])
        if r["idle_while_job_ms"]:
            metrics.record(f"host_idle_while_job_ms_{k}_{tag}", r["idle_while_job_ms"])
        metrics.record(f"host_idle_rt_ms_{k}_{tag}", r["idle_rt_ms"])
        metrics.record(f"host_idle_max_ms_{k}_{tag}", r["idle_max_ms"])
        if lab in census or r["host_ms"]:
            metrics.record(f"host_python_ms_{k}_{tag}", r["python_ms"])
    summary = {
        "case": case,
        "pos": p,
        "wall": wall,
        "walls": walls,
        "device": device,
        "crit_chip": crit,
        "rt_wall": wall_rt,
        "rt_span": span,
        "device_gap": sum(rp["devgap"].values()),
        "device_gap_scale": fit,
        "host_idle_max": sum(rp0["idle"].values()),
        "host_idle": sum(rp["idle"].values()),
        "replay_busy": rp["busy"],
        "replay_device_end": rp["device_end"],
        "engram_exposed": eng,
        "pre_walls": pw,
        "ship_walls": sw,
        "census_ops": sum(len(v) for k, v in census.items() if k != WORKER),
        "census_ops_ms": sum(v for k, v in ops.items() if k != WORKER),
        "worker_ops": [len(census.get(WORKER, [])), round(ops.get(WORKER, 0.0), 3), top_ops.get(WORKER, [])],
        "jobs": m.jobs,
        "rt_jobs": rt_jobs,
        "engram_times": getattr(model, "engram_times", {}),
        "clean_marks": [(n_, round(t_, 3)) for n_, t_, _ in m.rows],
        "table": table,
    }
    metrics.record(f"host_map_{tag}", summary)
    print(
        f"[HP.1] {tag}: wall {wall:.2f} ms, device (busiest chip) {device:.2f}, exposed {wall - device:.2f}; rt wall "
        f"{wall_rt:.2f} span {span:.2f}; replay busy (chip {crit}) {rp['busy']:.2f} + device-side gaps "
        f"{sum(rp['devgap'].values()):.2f} (rt gaps x {fit:.3f}) + host-induced idle {sum(rp['idle'].values()):.2f} "
        f"(no device-side gap: {sum(rp0['idle'].values()):.2f}), modelled device end "
        f"{rp['device_end']:.2f}; "
        f"census {summary['census_ops']} op calls {summary['census_ops_ms']:.2f} ms (main thread); engram worker op "
        f"calls {summary['worker_ops']}",
        flush=True,
    )
    print(
        f"[HP.1] {tag} segment | idle | idle while job | device-side gaps | idle max | idle rt | host | in ops | "
        "python | calls | "
        "busy | top ops"
    )
    for lab, r in table.items():
        print(
            f"[HP.1] {tag} {lab} | {r['idle_ms']:.2f} | {r['idle_while_job_ms']:.2f} | {r['devgap_ms']:.2f} | "
            f"{r['idle_max_ms']:.2f} | "
            f"{r['idle_rt_ms']:.2f} | "
            f"{r['host_ms']:.2f} | {r['ops_ms']:.2f} | {r['python_ms']:.2f} | {r['op_calls']} | "
            f"{r['device_busy_ms']:.2f} | {r['top_ops']}",
            flush=True,
        )
    for j in m.jobs:
        print(
            f"[HP.1] {tag} engram job layer {j['layer']}: host {j['t0']:.2f} -> {j['t1']:.2f} ms, ops launched "
            f"meanwhile {j['id1'] - j['id0']}, phases " + ", ".join(f"{k} {v:.2f}" for k, v in j["times"].items()),
            flush=True,
        )
    try:
        import json
        from pathlib import Path

        d = Path(S.art) / "idle_map"
        d.mkdir(parents=True, exist_ok=True)
        tok = os.environ.get("BRINGUP_POS_TOKENS", "prose")
        f = d / f"hp1_{tag}_t{tok}.json"
        f.write_text(json.dumps(summary, indent=1, default=str))
        print(f"[HP.1] side record {f}", flush=True)
    except OSError as e:
        print(f"[HP.1] side record not written: {e}")
    return summary


@mesh_parametrize(timeout_s=0)
def test_host_idle_map(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP

    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode"
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:  # (as test_skip_positions)
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    assert chunk == sum(LENS), f"run with BRINGUP_CHUNK={sum(LENS)} (the 4x2k chunk)"
    p = int(os.environ.get("IDLE_POS", "145408"))
    n_runs = int(os.environ.get("IDLE_RUNS", "7"))
    cases = [c for c in os.environ.get("IDLE_CASES", "single8192,4x2k").split(",") if c.strip()]
    assert set(cases) <= {"single8192", "4x2k"}, cases
    assert p % 2048 == 0 and p >= chunk, f"IDLE_POS {p}: a 2048-aligned history >= a chunk (the previous chunk)"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)  # F282: every chunk here is last=False
    # one load for every IDLE_POS (the slots' capacity, as the packed ladder): the gate's two units share it
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // chunk) * chunk
    want = max(cap, int(S.data["target"]["seq"]))
    assert p + chunk <= want, f"IDLE_POS {p} + {chunk} > the slots' capacity {want}"
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(len(LENS)))  # (the runtime's KV cache: one slot a segment)
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, chunk, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    saved_state = model.state
    print(
        f"HOST_HIDE={settings.get('HOST_HIDE')} ENGRAM_TABLE={settings.get('ENGRAM_TABLE')} cases {cases} at p{p}, "
        f"{len(LENS)} slots at {want}",
        flush=True,
    )
    text = PositionGolden(S, (len(LENS) - 1) * SHIFT + p + chunk, chunk).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    tr = Tracker()
    try:
        st0 = runtime.state(kv, 0)
        _instrument(model, tr, type(st0))
        out = {}
        for case in cases:
            ctx = ExitStack()
            if case == "single8192":
                ctx.enter_context(_pc.packed("off"))
            else:
                ctx.enter_context(_pc.packed("on"))
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                if case == cases[0] and model._engram_full:  # HOST_HIDE=on: TP-sharded upload + gather == replicated
                    _check_tp_rows(model, mesh_device, text[p : p + chunk])
                out[case] = _measure(case, p, n_runs, runtime, kv, mesh_device, layers, text, chunk, tr)
        for case, r in out.items():
            top = list(r["table"].items())[:10]
            print(
                f"[HP.1] p{p} {case}: wall {r['wall']:.2f} device {r['device']:.2f} exposed "
                f"{r['wall'] - r['device']:.2f} ms; top idle: " + ", ".join(f"{k} {v['idle_ms']:.2f}" for k, v in top),
                flush=True,
            )
    finally:
        tr.restore()
        model.state = saved_state
        _free_states(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)

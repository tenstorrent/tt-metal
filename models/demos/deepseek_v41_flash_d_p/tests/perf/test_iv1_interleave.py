# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IV.1 (OWNER 2026-12-06, investigation, no model change): is any 51k / 128k ladder cell really slower with the
indexer score's qk matmul at LoFi, and where does the back-to-back walls' variance come from (OV-128, OV-129, OV-130).
(IV.1 ran IL.0's INDEXER_QK_FIDELITY hifi2 / lofi, removed by LC.1; the sides are now INDEXER_QK_LOFI off / on.)

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode; the gate's packed walls env). The chunks are
exactly the ladder's back-to-back ones (tests/packed/ladder_common.packed_b2b / packed_resumed_b2b; the single served
entry: tests/test_skip_positions._b2b_single / _b2b_resumed_single): the serving entry (runtime.prefill_packed /
prefill_chunk, acks off), every engine input made before the clock, the real previous chunk synced and untimed, then
    steady   LADDER_B2B_N chunks of set 0 at base + j x len, no sync between, one at the end;
    resumed  LADDER_B2B_N rounds [steady chunk of set j % 2, resumed chunk (write_start = start + 128) of set 1 - j % 2],
             every run 64 x (run mod 16) rows lower;
the KV cache 2 x the segments' slots (set 1 in slots [n, 2n); single: slots 0 and 1).

Per cell (history, case, kind) IV1_ROUNDS rounds; a round runs every VARIANT once in a seeded random order:
    off, on          INDEXER_QK_LOFI (call-time), back to back (the A / B);
    sync             (IV1_SYNC=<side>, default on; "" = none) the same chunks with a sync after EVERY chunk:
                     each chunk's own synced wall (OV-130: what back to back adds, per chunk).
IV1_XPOS=1 (OV-130): per (case, kind) the HISTORIES of IV1_POS are the variants instead (the first side's value):
every round runs each history once in a seeded random order (key <case>|<kind>|xpos, variant = the history).
IV1_DUMP_MS > 0: a faulthandler watchdog dumps every thread's stack when a layer call (not layer 1) runs longer
(<IV1_OUT>.stacks.txt).
Every variant's programs are warmed before the rounds; program-cache misses are refused in the rounds (builds = 0).
The stamp level rotates by round over IV1_LEVELS (default chunk,layer,fine; every variant of a round the same level):
    chunk   device-clock stamps (gather_hide.Stamps, compute core (0, 0), every chip) at the clock's start, before every
            chunk's call and after the last call (5-8 stamps a run);
    layer   + one at every layer's entry (model.layer) and at the embed;
    fine    + one at every change of profiler section (profiler.signpost) inside every layer.
Recorded per timed run: wall, every chunk's host call start / return (perf_counter), the host intervals of
wait_engram / begin_packed / begin_chunk / embed / end_packed / _host_ids_packed / every layer call, gc collections,
the stamps (name, host ms at enqueue, ticks per chip), the order position. A separate process (tests/perf/
iv1_telemetry.py) samples every chip's AICLK / temperature / power / current from the driver's sysfs and the host's
memory-pressure counters (vmstat direct reclaim / compaction / major faults / swap-ins, PSI) every IV1_TELEM_MS
(default 2) ms while a run is timed (OV-128: no GIL shared, no command queue touched). Every host interval and chunk
call carries the main thread's rusage at both ends (user / sys ms, minor / major faults, voluntary / involuntary
context switches); proc_ru: the process's over the run.

Raw records -> IV1_OUT (json.gz) + <IV1_OUT>.telem.bin; analysis offline (tests/perf/iv1_tables.py).

    BRINGUP_CHUNK=8192 <the walls env> IV1_POS=51200,131072 IV1_CASES=4x2k,4x1792s,8x1k,single \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_iv1_interleave.py
"""

from __future__ import annotations

import faulthandler
import gc
import gzip
import importlib
import json
import os
import random
import resource
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, misses_allowed
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(
    importlib.import_module(_pc.__name__)
)  # (the runner keeps helpers of an earlier request; DS41-547)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "IV1_POS",
    "IV1_CASES",
    "IV1_KINDS",
    "IV1_ROUNDS",
    "IV1_SIDES",
    "IV1_SYNC",
    "IV1_LEVELS",
    "IV1_OUT",
    "IV1_TELEM_MS",
    "IV1_SEED",
    "IV1_DUMP_MS",
    "IV1_XPOS",
    "IV1_OPS",
    "IV1_PYSPY",
    "LADDER_B2B_N",
)
BATCH_POS_VARS = ("IV1_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096  # (test_packed_walls.SHIFT: lane k reads the text from k x SHIFT)
REPLAY = 128
WARM_MAX = 12


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


class Rec:
    """One timed run's host marks and device-clock stamps."""

    def __init__(self, st):
        self.st, self.on, self.level = st, False, "chunk"
        self.t0, self.stamps, self.host, self.gcs, self.jobs = 0.0, [], [], [], []
        self.layer, self.sec = None, None

    def start(self, level: str) -> None:
        self.level, self.stamps, self.host, self.gcs, self.jobs = level, [], [], [], []
        self.layer, self.sec = None, None
        self.t0 = time.perf_counter()
        self.on = True

    def now(self) -> float:
        return round((time.perf_counter() - self.t0) * 1e3, 4)

    @staticmethod
    def ru() -> tuple:
        """The calling thread's (user ms, sys ms, minor faults, major faults, voluntary / involuntary switches)."""
        r = resource.getrusage(resource.RUSAGE_THREAD)
        return (
            round(r.ru_utime * 1e3, 3),
            round(r.ru_stime * 1e3, 3),
            r.ru_minflt,
            r.ru_majflt,
            r.ru_nvcsw,
            r.ru_nivcsw,
        )

    def stamp(self, name: str) -> None:
        t = self.now()
        self.stamps.append((name, t, self.st("compute")))

    def gc_cb(self, phase, info) -> None:
        if self.on:
            self.gcs.append((phase, self.now(), info.get("generation")))


class Dump:
    """IV1_DUMP_MS > 0: faulthandler's C watchdog (no GIL needed) dumps every thread's Python stack when one wrapped
    layer call runs longer than the threshold (layer 1's engram wait excluded); a line after it names the call."""

    def __init__(self, path: str, ms: float):
        self.ms, self.f = ms, (open(path, "w") if ms > 0 else None)

    def arm(self, label: str) -> None:
        if self.f is not None and label != "L1":
            faulthandler.dump_traceback_later(self.ms / 1e3, repeat=False, file=self.f)

    def done(self, label: str, ms: float, where: str) -> None:
        if self.f is None or label == "L1":
            return
        faulthandler.cancel_dump_traceback_later()
        if ms > self.ms:
            self.f.write(f"^^^ {label} {ms:.1f} ms {where}\n")
            self.f.flush()

    def note(self, text: str) -> None:
        if self.f is not None:
            self.f.write(text + "\n")
            self.f.flush()


DUMP = None


class OpSlow:
    """IV1_OPS=1: every outermost ttnn op call (ttnn.decorators FastOperation / Operation, every ttnn.bringup.ds41
    callable) timed while a run is timed; kept: the calls longer than ``ms`` (name, start ms, ms, the thread's user /
    sys ms over it, the caller's file:line) and the host gaps between two op calls longer than ``ms`` (Python time,
    the caller of the op after it)."""

    def __init__(self, rec, ms: float = 2.0):
        self.rec, self.ms, self.depth, self.last = rec, ms, 0, None
        self.rows = []

    def reset(self):
        self.rows, self.last, self.depth = [], None, 0

    def wrap(self, fn, name):
        rec, me = self.rec, self

        def g(*a, **k):
            if not rec.on or me.depth:
                return fn(*a, **k)
            t0 = time.perf_counter()
            nm = getattr(a[0], "python_fully_qualified_name", name) if name == "op" and a else name
            if me.last is not None and (t0 - me.last) * 1e3 > me.ms:
                f = sys._getframe(1)
                me.rows.append(
                    (
                        "gap",
                        nm,
                        round((me.last - rec.t0) * 1e3, 2),
                        round((t0 - me.last) * 1e3, 2),
                        None,
                        f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}",
                    )
                )
            r0 = resource.getrusage(resource.RUSAGE_THREAD)
            me.depth += 1
            try:
                return fn(*a, **k)
            finally:
                me.depth -= 1
                t1 = time.perf_counter()
                me.last = t1
                if (t1 - t0) * 1e3 > me.ms:
                    r1 = resource.getrusage(resource.RUSAGE_THREAD)
                    f = sys._getframe(1)
                    me.rows.append(
                        (
                            "op",
                            nm,
                            round((t0 - rec.t0) * 1e3, 2),
                            round((t1 - t0) * 1e3, 2),
                            (
                                round((r1.ru_utime - r0.ru_utime) * 1e3, 2),
                                round((r1.ru_stime - r0.ru_stime) * 1e3, 2),
                                r1.ru_nvcsw - r0.ru_nvcsw,
                            ),
                            f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}",
                        )
                    )

        return g


def _wrap(obj, name, fn_before=None, rec=None, label=None):
    """obj.name timed (host interval into rec.host as (label, t_in, t_out)); fn_before(args) runs first. Returns undo."""
    orig = getattr(obj, name)
    had = obj.__dict__.get(name) if hasattr(obj, "__dict__") else None

    def g(*a, **k):
        if rec is None or not rec.on:
            return orig(*a, **k)
        if fn_before is not None:
            fn_before(a)
        lab = label(a) if callable(label) else (label or name)
        t, r0 = rec.now(), rec.ru()
        if DUMP is not None and lab.startswith("L"):
            DUMP.arm(lab)
        try:
            return orig(*a, **k)
        finally:
            t1 = rec.now()
            if DUMP is not None and lab.startswith("L"):
                DUMP.done(lab, t1 - t, f"at {t:.1f} ms")
            rec.host.append((lab, t, t1, r0, rec.ru()))

    setattr(obj, name, g)

    def undo():
        if had is not None:
            setattr(obj, name, had)
        else:
            try:
                delattr(obj, name)
            except AttributeError:
                pass

    return undo


@pytest.mark.timeout(6 * 3600)
def test_iv1_interleave(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtIndexer
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cases = _env_list("IV1_CASES", ["4x2k", "4x1792s", "8x1k", "single"])
    kinds = _env_list("IV1_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("IV1_POS", ["51200", "131072"])]
    rounds = int(os.environ.get("IV1_ROUNDS", "24"))
    sides = _env_list("IV1_SIDES", ["off", "on"])
    sync_side = os.environ.get("IV1_SYNC", "on").strip()
    levels = _env_list("IV1_LEVELS", ["chunk", "layer", "fine"])
    seed = int(os.environ.get("IV1_SEED", "11"))
    n = L.b2b_n()
    variants = list(sides) + (["sync"] if sync_side else [])
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max([len(L.CASES[c]) for c in cases if c in L.CASES] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(max(2, 2 * nmax)))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    span_max = max([max(L.CASES[c]) for c in cases if c in L.CASES] + [CHUNK])
    ahead = max(2048 + CHUNK, n * span_max + SHIFT // 2 + CHUNK)
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + ahead, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    top = min(cap, model.max_seq, int(runtime.config.max_seq_len))
    sp = int(tuple(mesh_device.shape)[0])
    st = gather_hide.stamps(mesh_device)
    assert st is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, st)
    rec = Rec(st)

    # the plain indexers' INDEXER_QK_LOFI is call-time (IL.1): prove the switch reaches the score's options
    ix = next(
        (b.indexer for i in model.layers if type(getattr(b := model.blocks[i], "indexer", None)) is TtIndexer), None
    )
    assert ix is not None, "no plain TtIndexer in the loaded layers"
    for fid in sides + ([sync_side] if sync_side else []):
        with _pc.switch("INDEXER_QK_LOFI", fid):
            assert bool(ix.score_qk) == (fid == "on"), f"INDEXER_QK_LOFI={fid} does not reach TtIndexer.score_qk"

    # ------------------------------------------------------------------ instrumentation
    undo = []

    def layer_before(a):
        rec.layer, rec.sec = int(a[0]), None
        if rec.level in ("layer", "fine"):
            rec.stamp(f"L{int(a[0])}")

    def embed_before(a):
        rec.layer, rec.sec = -1, None
        if rec.level in ("layer", "fine"):
            rec.stamp("embed")

    undo.append(_wrap(model, "layer", layer_before, rec, lambda a: f"L{int(a[0])}"))
    undo.append(_wrap(model, "embed", embed_before, rec, "embed"))
    for name in ("wait_engram", "begin_packed", "begin_chunk", "end_packed"):
        if hasattr(model, name):
            undo.append(_wrap(model, name, None, rec, name))
    if hasattr(model, "_wait_job"):  # (the engram jobs' own times: HS.3's chain_t in steady-clock us)
        o_wait = model._wait_job

        def wait_job(layer):
            had = model.engram_times.get(layer)
            o_wait(layer)
            t = model.engram_times.get(layer)
            if rec.on and t is not None and t is not had:
                rec.jobs.append(
                    (int(layer), rec.now(), {k: v for k, v in t.items() if isinstance(v, (int, float, tuple))})
                )

        model._wait_job = wait_job
        undo.append(lambda: model.__dict__.pop("_wait_job", None))
    for name in ("_host_ids_packed",):
        if hasattr(runtime, name):
            undo.append(_wrap(runtime, name, None, rec, name))
    o_sign = profiler.signpost

    def signpost(name):
        if rec.on and rec.level == "fine" and rec.layer is not None and name != rec.sec:
            rec.sec = name
            rec.stamp(f"L{rec.layer}:{name}")
        return o_sign(name)

    monkeypatch.setattr(profiler, "signpost", signpost)
    gc.callbacks.append(rec.gc_cb)
    ops = None
    if os.environ.get("IV1_OPS", "").strip() not in ("", "0"):
        from ttnn import decorators as _dec

        ops = OpSlow(rec)
        for cls in (_dec.FastOperation, _dec.Operation):
            o_call = cls.__call__

            def mk(o_call=o_call):
                def call(self_, *a, **k):
                    return w(self_, *a, **k)

                w = ops.wrap(o_call, "op")
                return call

            monkeypatch.setattr(cls, "__call__", mk())
        mod = ttnn.bringup.ds41
        for name in dir(mod):
            if name.startswith("_") or name.endswith("_t") or name[0].isupper():
                continue
            fn = getattr(mod, name)
            if not callable(fn) or isinstance(fn, type) or type(fn).__name__ == "module":
                continue
            monkeypatch.setattr(mod, name, ops.wrap(fn, f"ds41.{name}"))
    pyspy = os.environ.get("IV1_PYSPY", "").strip()  # (a py-spy binary: one native profile a timed run)
    if pyspy:
        import ctypes
        import signal

        PR_SET_PTRACER, PR_SET_PTRACER_ANY = 0x59616D61, ctypes.c_ulong(-1)
        assert ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0) == 0
    spy_n = [0]
    global DUMP
    dump_ms = float(os.environ.get("IV1_DUMP_MS", "0") or 0)

    # ------------------------------------------------------------------ telemetry (separate process)
    out = os.environ.get("IV1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/iv1/iv1.json.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    telem_path = out + ".telem.bin"
    DUMP = Dump(out + ".stacks.txt", dump_ms) if dump_ms > 0 else None
    tel = subprocess.Popen(
        [
            sys.executable,
            "-I",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "iv1_telemetry.py"),
            telem_path,
            os.environ.get("IV1_TELEM_MS", "2"),
            str(os.getpid()),
        ],
        stdin=subprocess.PIPE,
    )

    def telem(on: bool) -> None:
        try:
            tel.stdin.write(b"1" if on else b"0")
            tel.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "b2b_n": n,
            "rounds": rounds,
            "variants": variants,
            "sync_side": sync_side,
            "levels": levels,
            "ghz": ghz,
            "seed": seed,
            "device_ids": [int(d) for d in mesh_device.get_device_ids()],
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "telem": telem_path,
            "perf_counter_is_monotonic": time.get_clock_info("perf_counter").implementation,
        }
    }

    def dump():
        with gzip.open(out, "wt") as f:
            json.dump(report, f, default=str)

    # ------------------------------------------------------------------ the chunks
    class Cell:
        def __init__(self, case, h, kind):
            self.case, self.h, self.kind = case, h, kind
            self.single = case == "single"
            self.lens = (CHUNK,) if self.single else L.CASES[case]
            self.nseg = len(self.lens)
            self.it = 0
            self.run = 0
            span = max(self.lens)
            self.base0 = L.b2b_base(h, span, n, top)
            self.nb = L.rb_bases(self.base0, span) if kind == "resumed" else 1

        def desc(self, segs):
            if self.case == "4x2k":
                return ChunkDescriptor.packed(CHUNK, segs)
            return GluedChunk(CHUNK, tuple(segs))

        def make(self, start_of, ws: bool, group: int):
            """One chunk's engine input (made before the clock) and its call. ``start_of(k)``: segment k's start."""
            if self.single:
                s = start_of(0)
                slot, shift = (0, 0) if group == 0 else (1, CHUNK // 2)
                toks = text[s + shift : s + shift + CHUNK]
                assert len(toks) == CHUNK
                pay = R.server_payload(toks.tolist(), s, s + CHUNK, chunk=CHUNK, sp=sp)
                inp = C.payload_tensor(mesh_device, pay)
                w = s + REPLAY if ws else None

                def call(inp=inp, s=s, w=w, slot=slot):
                    saved = model.state
                    try:
                        runtime.prefill_chunk(
                            inp, kv, slot_id=slot, actual_start=s, actual_end=s + CHUNK, global_write_start=w
                        )
                    finally:
                        model.state = saved  # DS41-359

                return inp, call
            order = [(k + self.it) % self.nseg for k in range(self.nseg)]
            self.it += 1
            segs, ids = [], []
            for k in order:
                s = start_of(k)
                w = s + REPLAY if ws else None
                segs.append(Segment(group * self.nseg + k, s, s + self.lens[k], w))
                o = k * SHIFT + group * (SHIFT // 2) + s
                assert o + self.lens[k] <= len(text), "the text is too short"
                ids.append(text[o : o + self.lens[k]].long())
            desc = self.desc(segs)
            inp = runtime.make_packed_input(desc, ids)

            def call(inp=inp, desc=desc):
                runtime.prefill_packed(inp, kv, desc, acks=False)

            return inp, call

        def plan(self):
            """[(start_of, ws, group, label)] of one run: element 0 the untimed previous chunk."""
            lens = self.lens
            if self.kind == "steady":
                base = self.base0
                out = [(lambda k, b=base: b - lens[k], False, 0, "prev")]
                for j in range(n):
                    out.append((lambda k, b=base, j=j: b + j * lens[k], False, 0, f"s{j}"))
                return out, base
            base = self.base0 - 64 * (self.run % self.nb)
            out = [(lambda k, b=base: b - lens[k], False, 0, "prev")]
            for j in range(n):
                for group, ws, lab in ((j % 2, False, f"s{j}"), (1 - j % 2, True, f"r{j}")):
                    out.append((lambda k, b=base, j=j: b + j * lens[k], ws, group, lab))
            return out, base

    def one(cell, variant, level):
        fid = sync_side if variant == "sync" else variant
        synced = variant == "sync"
        plan, base = cell.plan()
        cell.run += 1
        with _pc.switch("INDEXER_QK_LOFI", fid):
            inp, call = cell.make(*plan[0][:3])
            try:
                call()  # the real previous chunk, untimed
                model.sync()
            finally:
                ttnn.deallocate(inp)
            work = [cell.make(*p[:3]) + (p[3],) for p in plan[1:]]  # (the engine's H2D: before the clock)
            calls, syncs = [], []
            spy, spy_out = None, None
            try:
                if pyspy:
                    spy_n[0] += 1
                    spy_out = f"{out}.spy.{spy_n[0]}.txt"
                    spy = subprocess.Popen(
                        [
                            pyspy,
                            "record",
                            "--pid",
                            str(os.getpid()),
                            "--rate",
                            "500",
                            "--native",
                            "--threads",
                            "--format",
                            "raw",
                            "--output",
                            spy_out,
                            "--nonblocking",
                        ][:-1],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    time.sleep(1.5)  # (attach + symbols before the clock)
                model.sync()
                telem(True)
                self_ru0 = resource.getrusage(resource.RUSAGE_SELF)
                rec.start(level)
                if ops is not None:
                    ops.reset()
                t0 = rec.t0
                rec.stamp("begin")
                for i, (_, call, lab) in enumerate(work):
                    rec.stamp(f"c{i}")
                    a, r0 = rec.now(), rec.ru()
                    call()
                    calls.append((lab, a, rec.now(), r0, rec.ru()))
                    if synced:
                        model.sync()
                        syncs.append(rec.now())
                rec.stamp("end")
                t_end = rec.now()
                model.sync()
                wall = (time.perf_counter() - t0) * 1e3
                rec.on = False
                self_ru1 = resource.getrusage(resource.RUSAGE_SELF)
                telem(False)
                if spy is not None:
                    spy.send_signal(signal.SIGINT)
                    spy.wait(timeout=60)
            finally:
                rec.on = False
                for inp, *_ in work:
                    ttnn.deallocate(inp)
        clocks = st.read()
        slots = [s[2] for s in rec.stamps]
        return {
            "variant": variant,
            "level": level,
            "base": base,
            "t0_ns": int(t0 * 1e9),
            "wall": round(wall, 3),
            "per_chunk": round(wall / n, 3),
            "t_end": t_end,
            "calls": calls,
            "syncs": syncs,
            "stamps": [(a, b) for a, b, _ in rec.stamps],
            "clk": [[int(c[i]) for i in slots] for c in clocks],
            "host": list(rec.host),
            "gc": list(rec.gcs),
            "jobs": list(rec.jobs),
            "ops": [] if ops is None else list(ops.rows),
            "spy": spy_out,
            "main_ident": threading.main_thread().ident,
            "proc_ru": [
                round((self_ru1.ru_utime - self_ru0.ru_utime) * 1e3, 2),
                round((self_ru1.ru_stime - self_ru0.ru_stime) * 1e3, 2),
                self_ru1.ru_minflt - self_ru0.ru_minflt,
                self_ru1.ru_majflt - self_ru0.ru_majflt,
                self_ru1.ru_nvcsw - self_ru0.ru_nvcsw,
                self_ru1.ru_nivcsw - self_ru0.ru_nivcsw,
            ],
        }

    rng = random.Random(seed)
    builds_max = 0
    t_all = time.time()
    try:
        xpos = os.environ.get("IV1_XPOS", "").strip() not in ("", "0")
        groups = []  # (key, [(label, cell, variant)])
        if xpos:  # IV1_XPOS=1 (OV-130): the histories interleaved in the same rounds, the first side only
            for case in cases:
                for kind in kinds:
                    groups.append((f"{case}|{kind}|xpos", [(str(h), Cell(case, h, kind), variants[0]) for h in pos]))
        else:
            for h in pos:
                for case in cases:
                    for kind in kinds:
                        cell = Cell(case, h, kind)
                        groups.append((f"{case}|{kind}|{h}", [(v, cell, v) for v in variants]))
        for key, units in groups:
            single = units[0][1].single
            with ExitStack() as es:
                if not single:
                    es.enter_context(packed("on"))
                    es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                # warm-up: every unit until a run adds no program (at least 2 runs each)
                warm = {}
                for lab, cell, v in units:
                    ws_ = []
                    e = cache_entries(mesh_device)
                    for _ in range(WARM_MAX):
                        ws_.append(one(cell, v, "fine")["wall"])  # (the fine level builds the stamps too)
                        e2 = cache_entries(mesh_device)
                        if len(ws_) >= 2 and (e2 is None or e2 == e):
                            break
                        e = e2
                    else:
                        raise AssertionError(f"{key} {lab}: not warm after {WARM_MAX} runs")
                    warm[lab] = ws_
                e0 = cache_entries(mesh_device)
                runs = []
                misses_allowed(mesh_device, False)
                try:
                    for r in range(rounds):
                        level = levels[r % len(levels)]
                        for k, (lab, cell, v) in enumerate(rng.sample(units, len(units))):
                            if DUMP is not None:
                                DUMP.note(f"### {key} round {r} {lab} {level}")
                            x = one(cell, v, level)
                            x.update(round=r, order=k, variant=lab, h=cell.h)
                            runs.append(x)
                finally:
                    misses_allowed(mesh_device, True)
                e1 = cache_entries(mesh_device)
            nb = -1 if e0 is None or e1 is None else e1 - e0
            builds_max = max(builds_max, nb)
            cell_out = out.replace(".json.gz", "") + "." + key.replace("|", "_") + ".json.gz"
            with gzip.open(cell_out, "wt") as f:
                json.dump(
                    {
                        "warm": warm,
                        "runs": runs,
                        "builds": nb,
                        "base0": {lab: cell.base0 for lab, cell, _ in units},
                        "nb": {lab: cell.nb for lab, cell, _ in units},
                    },
                    f,
                    default=str,
                )
            report[key] = {"file": cell_out, "builds": nb}
            med = {}
            for lab, _, _ in units:
                xs = sorted(x["per_chunk"] for x in runs if x["variant"] == lab)
                med[lab] = xs[len(xs) // 2] if xs else 0.0
            print(
                f"IV1 {key}: per-chunk wall medians "
                + ", ".join(f"{v} {m:.2f}" for v, m in med.items())
                + f" ms ({rounds} rounds), builds {nb}",
                flush=True,
            )
            dump()
    finally:
        if DUMP is not None:
            faulthandler.cancel_dump_traceback_later()
            DUMP.f.close()
            DUMP = None
        gc.callbacks.remove(rec.gc_cb)
        for u in reversed(undo):
            u()
        try:
            tel.stdin.close()
            tel.wait(timeout=10)
        except Exception:  # noqa: BLE001
            tel.kill()
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"IV1 -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("iv1_out", out)
    assert builds_max <= 0, f"program builds after warm-up: {builds_max}"

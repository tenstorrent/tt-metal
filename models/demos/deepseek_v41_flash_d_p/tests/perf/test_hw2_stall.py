# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.2 (DS41-527, OWNER 2026-12-06): the mechanism of the host stall windows, on IV.1's interleaved probe.

IV.1's probe (tests/perf/test_iv1_interleave.py: the ladder's back-to-back chunks through the serving entry, one
load of layers 0-20, seeded interleaving, 0 builds) with, in every run:
  - engram stamps (steady clock, ms from the run's t0, with the thread): every engram job's lookup / pack (C++
    fill_job / glued_job), its staging (stage_tp*, fill_tp*), every H2D copy (engram._COPY_TO_DEVICE: the upload's
    enqueue_write_shards; one a piece), the chain's wait, the first layer's chain job, the deferred jobs' submit;
  - every thread's CPU ticks before and after the run (outside the clock);
and per variant (HW2_VARIANTS, comma list; every round runs each once in a seeded random order):
    off      nothing more (the committed path);
    smp      + the native sampler (tests/perf/hw2_sampler.c): the main thread every HW2_PERIOD_US (250) us, the
             per-chip dispatch workers and the busy floating threads HW2_PER_TICK (4) a tick, round robin; every
             watched thread's schedstat (on-CPU / runqueue-wait ns) every 4 ticks;
    ccd      smp + the main thread alone on one L3 (the CCD with the fewest busy pinned workers; its pinned workers
             moved to the SMT siblings of workers on other CCDs; every other floating thread off that CCD);
             restored after the run;
    ccdns    ccd without the sampler;
    ucm      uclamp_min 1024 on the main thread (sched_setattr; schedutil keeps its CPU at the top P-state while it
             runs, instead of the P1 / P2 it decays to while the thread blocks); 0 again after the run;
    uca      uclamp_min 1024 on every thread of the process (dispatch workers, engram pool / chain / worker too);
    ucasmp   uca + the sampler (the per-sample APERF / MPERF shows the clock).
    hcoff,   UC.1: the shipped switch HOST_UCLAMP (tt/host_clamp.py, call-time) = off / on for the whole run, the
    hcon     untimed previous chunk included (its begin applies the value, so the timed chunks find it applied); the
             model's clamp is put to off once before the rounds and back to the process's value after; hc variants
             do not mix with ucm / uca / ucasmp (those reset every thread behind the model's back).
Raw: HW2_OUT (json.gz, per cell files) + <out>.<cell>.npz (samples, schedstat per run) + <out>.maps (symbols).
Analysis: tests/perf/hw2_tables.py <HW2_OUT>.

    BRINGUP_CHUNK=8192 <the walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw2_stall.py          # (resident submit)
"""

from __future__ import annotations

import gc
import gzip
import importlib
import json
import os
import random
import resource
import threading
import time
from contextlib import ExitStack

import numpy as np
import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, misses_allowed
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tests.perf import test_iv1_interleave as IV

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request)
CHUNK, packed = _pc.CHUNK, _pc.packed
Rec, _wrap, _env_list = IV.Rec, IV._wrap, IV._env_list

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "HW2_POS",
    "HW2_CASES",
    "HW2_KINDS",
    "HW2_ROUNDS",
    "HW2_VARIANTS",
    "HW2_LEVELS",
    "HW2_OUT",
    "HW2_SEED",
    "HW2_PERIOD_US",
    "HW2_PER_TICK",
    "LADDER_B2B_N",
)
BATCH_POS_VARS = ("HW2_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096  # (test_packed_walls.SHIFT: lane k reads the text from k x SHIFT)
REPLAY = 128
WARM_MAX = 12


@pytest.mark.timeout(6 * 3600)
def test_hw2_stall(mesh_device, monkeypatch):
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
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    from models.demos.deepseek_v41_flash_d_p.tests.perf import hw2_sampler as HS
    from models.demos.deepseek_v41_flash_d_p.tt import engram as EG
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as EHC
    from models.demos.deepseek_v41_flash_d_p.tt import ids_read as IDR
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model

    cases = _env_list("HW2_CASES", ["4x2k", "single"])
    kinds = _env_list("HW2_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("HW2_POS", ["131072"])]
    rounds = int(os.environ.get("HW2_ROUNDS", "21"))
    variants = _env_list("HW2_VARIANTS", ["off", "smp", "ccd"])
    levels = _env_list("HW2_LEVELS", ["chunk"])
    seed = int(os.environ.get("HW2_SEED", "52"))
    period_us = int(os.environ.get("HW2_PERIOD_US", "250"))
    per_tick = int(os.environ.get("HW2_PER_TICK", "4"))
    n = L.b2b_n()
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

    # engram stamps (any thread): (name, native tid, t_in ms, t_out ms, extra)
    eng = []

    def stamped(fn, name, extra=None):
        def g(*a, **k):
            if not rec.on:
                return fn(*a, **k)
            t = rec.now()
            try:
                return fn(*a, **k)
            finally:
                eng.append((name, threading.get_native_id(), t, rec.now(), None if extra is None else extra(a, k)))

        g.__wrapped__ = fn
        return g

    def h2d_extra(a, k):
        try:
            d = a[1]
            return int(d.volume()) if hasattr(d, "volume") else None
        except Exception:  # noqa: BLE001
            return None

    monkeypatch.setattr(EG, "_COPY_TO_DEVICE", stamped(EG._COPY_TO_DEVICE, "h2d", h2d_extra))
    for name in ("fill_tp", "fill_tp_lanes", "fill_tp_glued", "stage_tp_glued", "stage_tp"):
        if hasattr(EG.TtEngramRows, name):
            monkeypatch.setattr(EG.TtEngramRows, name, stamped(getattr(EG.TtEngramRows, name), name))
    monkeypatch.setattr(EG.TtEngramRows, "upload", staticmethod(stamped(EG.TtEngramRows.upload, "upload")))
    for name in ("fill_job", "glued_job"):
        monkeypatch.setattr(EHC, name, stamped(getattr(EHC, name), name))
    monkeypatch.setattr(IDR.PendingIds, "wait", stamped(IDR.PendingIds.wait, "chain_wait"))
    for name in ("_chain_job", "_after_chain"):
        fn = TtDS41Model.__dict__[name].__func__  # (staticmethods: an instance attribute, no self)
        setattr(model, name, stamped(fn, name))
        undo.append(lambda name=name: model.__dict__.pop(name, None))
    o_submit = model._submit_pending

    def submit_pending():
        if rec.on and model._engram_pending:
            eng.append(("submit", threading.get_native_id(), rec.now(), rec.now(), sorted(model._engram_pending)))
        return o_submit()

    model._submit_pending = submit_pending
    undo.append(lambda: model.__dict__.pop("_submit_pending", None))
    o_sign = profiler.signpost

    def signpost(name):
        if rec.on and rec.level == "fine" and rec.layer is not None and name != rec.sec:
            rec.sec = name
            rec.stamp(f"L{rec.layer}:{name}")
        return o_sign(name)

    monkeypatch.setattr(profiler, "signpost", signpost)
    gc.callbacks.append(rec.gc_cb)

    # ------------------------------------------------------------------ sampler + thread map
    out = os.environ.get("HW2_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/hw2/hw2.json.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    main_tid = threading.get_native_id()
    tmap0 = HS.threads()
    workers = HS.pinned_workers()  # [(cpu, tid)]: tt-metal's per-chip dispatch workers
    wtids = [t for _, t in workers]
    # the busy floating threads (engram pool, chain, engram worker, ...): CPU ticks over one warm chunk (below)
    smp = {"s": None, "busy": []}

    def l3_groups():
        g = {}
        for c in range(os.cpu_count()):
            try:
                with open(f"/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list") as f:
                    key = f.read().strip()
            except OSError:
                continue
            g.setdefault(key, []).append(c)
        return [tuple(v) for v in g.values()]

    groups3 = l3_groups()
    wcpu = {c: t for c, t in workers}
    # the CCD for the main thread: fewest busy pinned workers; its workers -> SMT siblings of workers elsewhere
    ccd = min(groups3, key=lambda g: (sum(c in wcpu for c in g), -g[0]))
    sib = {}
    for c in range(os.cpu_count()):
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                sib[c] = [int(x) for x in f.read().replace("-", ",").split(",") if x.strip()]
        except OSError:
            sib[c] = [c]
    spare = [s for c, _ in workers if c not in ccd for s in sib[c] if s != c and s not in ccd and s not in wcpu]
    moved = {wcpu[c]: (c, spare.pop(0)) for c in ccd if c in wcpu}
    rest = tuple(c for c in range(os.cpu_count()) if c not in ccd)

    class Aff:
        on = False
        saved = {}

    def affinity(on: bool) -> None:
        if on == Aff.on:
            return
        if on:
            Aff.saved = {}
            for tid in os.listdir("/proc/self/task"):
                tid = int(tid)
                try:
                    cur = tuple(sorted(os.sched_getaffinity(tid)))
                except OSError:
                    continue
                if tid == main_tid:
                    Aff.saved[tid] = cur
                    os.sched_setaffinity(tid, ccd)
                elif tid in moved:
                    Aff.saved[tid] = cur
                    os.sched_setaffinity(tid, (moved[tid][1],))
                elif len(cur) > 1 and any(c in ccd for c in cur):
                    Aff.saved[tid] = cur
                    try:
                        os.sched_setaffinity(tid, tuple(c for c in cur if c not in ccd) or rest)
                    except OSError:
                        pass
        else:
            for tid, cur in Aff.saved.items():
                try:
                    os.sched_setaffinity(tid, cur)
                except OSError:
                    pass
            Aff.saved = {}
        Aff.on = on

    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "b2b_n": n,
            "rounds": rounds,
            "variants": variants,
            "levels": levels,
            "ghz": ghz,
            "seed": seed,
            "device_ids": [int(d) for d in mesh_device.get_device_ids()],
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "main_tid": main_tid,
            "workers": workers,
            "ccd": ccd,
            "moved": {str(k): v for k, v in moved.items()},
            "l3": groups3,
            "period_us": period_us,
            "per_tick": per_tick,
            "threads0": {str(k): v for k, v in tmap0.items()},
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

    def uclamp(variant: str) -> None:
        """ucm: uclamp_min 1024 on the main thread; uca / ucasmp: on every thread of the process; else 0 everywhere."""
        on_all = variant in ("uca", "ucasmp")
        for tid in os.listdir("/proc/self/task"):
            tid = int(tid)
            v = 1024 if (on_all or (variant == "ucm" and tid == main_tid)) else 0
            if v or uclamp.dirty:
                HS.set_uclamp_min(tid, v)
        uclamp.dirty = variant in ("ucm", "uca", "ucasmp")

    from models.demos.deepseek_v41_flash_d_p.tt import host_clamp as HC

    hc = [v for v in variants if v in ("hcoff", "hcon")]
    assert not hc or not set(variants) & {"ucm", "uca", "ucasmp"}, "hcoff / hcon do not mix with ucm / uca / ucasmp"
    HC.apply("off")  # (the load applied the process's HOST_UCLAMP: every thread back to its previous clamp)
    uclamp.dirty = not hc
    assert HS.set_uclamp_min(main_tid, 0), "sched_setattr(uclamp_min) refused"

    def one(cell, variant, level):
        if variant not in ("hcoff", "hcon"):
            return _one(cell, variant, level)
        want = "on" if variant == "hcon" else "off"
        with _pc.switch("HOST_UCLAMP", want):
            r = _one(cell, variant, level)
            got = HC.get_util_min(main_tid)
            assert HC.applied() == want and got == (1024 if want == "on" else 0), (variant, HC.applied(), got)
        return r

    def _one(cell, variant, level):
        sampled = variant in ("smp", "ccd", "ucasmp") and smp["s"] is not None
        plan, base = cell.plan()
        cell.run += 1
        inp, call = cell.make(*plan[0][:3])
        try:
            call()  # the real previous chunk, untimed
            model.sync()
        finally:
            ttnn.deallocate(inp)
        work = [cell.make(*p[:3]) + (p[3],) for p in plan[1:]]  # (the engine's H2D: before the clock)
        calls = []
        del eng[:]
        affinity(variant in ("ccd", "ccdns"))
        uclamp(variant)
        try:
            model.sync()
            ticks0 = HS.cpu_ticks()
            sys0 = HS.sysstat()
            self_ru0 = resource.getrusage(resource.RUSAGE_SELF)
            if sampled:
                smp["s"].enable(True)
            rec.start(level)
            t0 = rec.t0
            rec.stamp("begin")
            for i, (_, call, lab) in enumerate(work):
                rec.stamp(f"c{i}")
                a, r0 = rec.now(), rec.ru()
                call()
                calls.append((lab, a, rec.now(), r0, rec.ru()))
            rec.stamp("end")
            t_end = rec.now()
            model.sync()
            wall = (time.perf_counter() - t0) * 1e3
            rec.on = False
            if sampled:
                smp["s"].enable(False)
            self_ru1 = resource.getrusage(resource.RUSAGE_SELF)
            ticks1 = HS.cpu_ticks()
            sys1 = HS.sysstat()
        finally:
            rec.on = False
            if smp["s"] is not None:
                smp["s"].enable(False)
            affinity(False)
            uclamp("off")
            for inp, *_ in work:
                ttnn.deallocate(inp)
        samples = smp["s"].drain() if sampled else None
        clocks = st.read()
        slots = [x[2] for x in rec.stamps]
        dticks = {}
        for tid, (u, sy, cpu, mn, mj) in ticks1.items():
            u0, s0, _, mn0, mj0 = ticks0.get(tid, (u, sy, cpu, mn, mj))
            if u - u0 or sy - s0 or mn - mn0 or mj - mj0:
                dticks[str(tid)] = (u - u0, sy - s0, cpu, mn - mn0, mj - mj0)
        return {
            "variant": variant,
            "level": level,
            "base": base,
            "t0_ns": int(t0 * 1e9),
            "wall": round(wall, 3),
            "per_chunk": round(wall / n, 3),
            "t_end": t_end,
            "calls": calls,
            "stamps": [(a, b) for a, b, _ in rec.stamps],
            "clk": [[int(c[i]) for i in slots] for c in clocks],
            "host": list(rec.host),
            "gc": list(rec.gcs),
            "jobs": list(rec.jobs),
            "eng": list(eng),
            "ticks": dticks,
            "sys": {k: sys1[k] - sys0[k] for k in sys1 if k in sys0},
            "proc_ru": [
                round((self_ru1.ru_utime - self_ru0.ru_utime) * 1e3, 2),
                round((self_ru1.ru_stime - self_ru0.ru_stime) * 1e3, 2),
                self_ru1.ru_minflt - self_ru0.ru_minflt,
                self_ru1.ru_majflt - self_ru0.ru_majflt,
                self_ru1.ru_nvcsw - self_ru0.ru_nvcsw,
                self_ru1.ru_nivcsw - self_ru0.ru_nivcsw,
            ],
        }, samples

    rng = random.Random(seed)
    builds_max = 0
    t_all = time.time()
    with open(out + ".maps", "w") as f:
        f.write(open("/proc/self/maps").read())
    try:
        groups = []  # (key, [(label, cell, variant)])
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
                tk0 = HS.cpu_ticks()
                for lab, cell, v in units:
                    ws_ = []
                    e = cache_entries(mesh_device)
                    for _ in range(WARM_MAX):
                        ws_.append(one(cell, v, "fine")[0]["wall"])  # (the fine level builds the stamps too)
                        e2 = cache_entries(mesh_device)
                        if len(ws_) >= 2 and (e2 is None or e2 == e):
                            break
                        e = e2
                    else:
                        raise AssertionError(f"{key} {lab}: not warm after {WARM_MAX} runs")
                    warm[lab] = ws_
                if smp["s"] is None and any(v in ("smp", "ccd", "ucasmp") for v in variants):
                    tk1 = HS.cpu_ticks()
                    busy = []
                    for tid, (u, sy, *_) in tk1.items():
                        u0, s0, *_ = tk0.get(tid, (u, sy, 0, 0, 0))
                        if tid != main_tid and tid not in wtids and (u + sy - u0 - s0) >= 20:
                            busy.append((u + sy - u0 - s0, tid))
                    smp["busy"] = [t for _, t in sorted(busy, reverse=True)][:64]
                    watch = wtids + smp["busy"]
                    smp["sched"] = [main_tid] + watch
                    smp["s"] = HS.Sampler(
                        os.path.dirname(out), main_tid, watch, smp["sched"], period_us=period_us, per_tick=per_tick
                    )
                    report["meta"]["busy"] = smp["busy"]
                    report["meta"]["sched"] = smp["sched"]
                    report["meta"]["maps"] = out + ".maps"
                    with open(out + ".maps", "w") as f:
                        f.write(smp["s"].maps)
                e0 = cache_entries(mesh_device)
                runs, npz = [], {}
                misses_allowed(mesh_device, False)
                try:
                    for r in range(rounds):
                        level = levels[r % len(levels)]
                        for k, (lab, cell, v) in enumerate(rng.sample(units, len(units))):
                            x, sm = one(cell, v, level)
                            x.update(round=r, order=k, variant=lab, h=cell.h)
                            if sm is not None:
                                npz[f"{len(runs)}_s"], npz[f"{len(runs)}_q"] = sm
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
            if npz:
                np.savez_compressed(cell_out.replace(".json.gz", ".npz"), **npz)
            report[key] = {"file": cell_out, "builds": nb}
            med = {}
            for lab, _, _ in units:
                xs = sorted(x["per_chunk"] for x in runs if x["variant"] == lab)
                med[lab] = xs[len(xs) // 2] if xs else 0.0
            print(
                f"HW2 {key}: per-chunk wall medians "
                + ", ".join(f"{v} {m:.2f}" for v, m in med.items())
                + f" ms ({rounds} rounds), builds {nb}",
                flush=True,
            )
            dump()
    finally:
        affinity(False)
        uclamp("off")
        HC.ensure()  # (UC.1: the process's own HOST_UCLAMP again)
        if smp["s"] is not None:
            smp["s"].stop()
        gc.callbacks.remove(rec.gc_cb)
        for u in reversed(undo):
            u()
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"HW2 -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("hw2_out", out)
    assert builds_max <= 0, f"program builds after warm-up: {builds_max}"

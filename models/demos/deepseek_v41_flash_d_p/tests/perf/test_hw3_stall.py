# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.3 (DS41-536, OWNER 2026-12-06/07): what keeps the chips' PCIe inbound path busy when the main thread's
fetch-queue stores stall (slow L2 / L8 / L14 calls), and two ways to schedule the engram upload, on HW.2's probe.

HW.2's interleaved probe (tests/perf/test_hw2_stall.py: the ladder's back-to-back chunks through the serving entry,
layers 0-20, seeded order, 0 builds after warm-up), with the process's HOST_UCLAMP (on, shipped) and in every run:
  - the native MMIO / command-queue hook (tests/perf/hw3_mmio.c): every fetch_queue_write (its uncached store's ns,
    the chip's store address -> /dev/tenstorrent/N), every issue_queue_push_back (bytes), and the reads, other stores,
    memcpys and queue-space waits above HW3_THR_US, with the thread, on CLOCK_MONOTONIC (= the run's host marks);
  - at the layer level: device stamps (gather_hide.Stamps, chip wall clock, every chip) at each layer call, right
    before and right after every engram upload (one a piece, from the uploading thread, in queue order), and one
    after the run's final sync: the run's "begin" and "fin" stamps are taken on an idle device, so each chip's
    stamps map onto the host clock linearly (hw3_tables.py);
  - HW.2's engram stamps (lookups, every H2D copy, the chain's wait, the deferred jobs' submit).
Variants (HW3_VARIANTS; every round runs each once in a seeded order):
    off   the committed path (the engram worker enqueues each upload when its job ends; 2 pieces of 26.8 MB);
    um    the uploads enqueued by the main thread instead, at the next layer call's start (all pending pieces), or
          at the layer's engram wait (the rows' consumer) if that comes first: no upload enqueue while the main thread
          dispatches, and the upload sits between two layers in the queue;
    pm    8 pieces (6.7 MB), the main thread enqueuing one at each layer call's start, the rest at the wait: the
          device pulls the rows in 8 shorter windows spread over the layers;
    p8    8 pieces, enqueued by the worker as off (the piece size alone);
    wk    tt-metal's per-chip dispatch workers that are pinned to a CPU another process busy-polls (a thread of another
          process pinned to that one CPU and >= 50 % busy, e.g. the Weka client's frontends) moved to a free CPU
          (``free_cpus``) for the run, then back (sched_setaffinity, reversible);
    wkum  wk + um.
    rpoff, WR.1: the shipped switch HOST_WORKER_REPIN (tt/worker_repin.py, call-time) = off / on for the whole run, the
    rpon   untimed previous chunk included (its begin applies the value, so the timed chunks find it applied); upload
           scheduling as off. They do not mix with wk / wkum.
Per run: every thread's schedstat (on-CPU / runqueue-wait ns) before and after (``sched``).
Raw: HW3_OUT (json.gz) + per cell <out>.<cell>.json.gz / .npz (hook records). Tables: tests/perf/hw3_tables.py.

    BRINGUP_CHUNK=8192 <the walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw3_stall.py          # (resident submit)
"""

from __future__ import annotations

import collections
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
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, misses_allowed
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tests.perf import test_iv1_interleave as IV

_pc = importlib.reload(
    importlib.import_module(_pc.__name__)
)  # (the runner keeps helpers of an earlier request; DS41-547)
CHUNK, packed = _pc.CHUNK, _pc.packed
_wrap, _env_list = IV._wrap, IV._env_list

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "HW3_POS",
    "HW3_CASES",
    "HW3_KINDS",
    "HW3_ROUNDS",
    "HW3_VARIANTS",
    "HW3_LEVELS",
    "HW3_OUT",
    "HW3_SEED",
    "HW3_THR_US",
    "HW3_PIECES",
    "LADDER_B2B_N",
)
BATCH_POS_VARS = ("HW3_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096  # (test_packed_walls.SHIFT)
REPLAY = 128
WARM_MAX = 12
KEEP_US = 50.0  # (hook records kept a run: every call >= this, every fetch-queue store >= this)


class Rec(IV.Rec):
    """IV.Rec with a lock around the stamp (the uploading thread stamps too) and a thread-safe slot counter."""

    def __init__(self, st):
        super().__init__(st)
        self.lock = threading.Lock()

    def stamp(self, name: str) -> None:
        with self.lock:
            t = self.now()
            self.stamps.append((name, t, self.st("compute")))


def _root_complex(n: int) -> str:
    """The PCIe root complex (host bridge) of /dev/tenstorrent/N."""
    try:
        p = os.path.realpath(f"/sys/class/tenstorrent/tenstorrent!{n}/device")
        return [x for x in p.split("/") if x.startswith("pci")][0]
    except (OSError, IndexError):
        return "?"


def sched() -> dict:
    """{tid: (on-CPU ns, runqueue-wait ns)} of every thread of this process."""
    out = {}
    for t in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{t}/schedstat") as f:
                a = f.read().split()
            out[int(t)] = (int(a[0]), int(a[1]))
        except (OSError, ValueError, IndexError):
            continue
    return out


def busy_foreign_cpus(window_s: float = 1.0, share: float = 0.5) -> set:
    """CPUs where a thread of ANOTHER process, pinned to that one CPU, ran >= ``share`` of ``window_s`` (a busy-poller:
    e.g. the Weka client's frontends). /proc of other users' processes is readable."""
    me = os.getpid()

    def snap():
        out = {}
        for p in os.listdir("/proc"):
            if not p.isdigit() or int(p) == me:
                continue
            try:
                tasks = os.listdir(f"/proc/{p}/task")
            except OSError:
                continue
            for t in tasks:
                try:
                    with open(f"/proc/{p}/task/{t}/stat") as f:
                        st = f.read()
                    rest = st[st.rindex(")") + 2 :].split()
                    cpus = os.sched_getaffinity(int(t))
                except (OSError, ValueError):
                    continue
                if len(cpus) == 1:
                    out[int(t)] = (next(iter(cpus)), int(rest[11]) + int(rest[12]))
        return out

    a = snap()
    time.sleep(window_s)
    b = snap()
    hz = os.sysconf("SC_CLK_TCK")
    return {c for t, (c, v) in b.items() if t in a and (v - a[t][1]) >= share * window_s * hz}


def free_cpus(contended: set, worker_cpus: set) -> list:
    """CPUs for the moved workers: not contended, not a worker's, their SMT sibling not contended; highest first."""
    out = []
    for c in sorted(os.sched_getaffinity(0), reverse=True):
        if c in contended or c in worker_cpus:
            continue
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                sib = {int(x) for x in f.read().replace("-", ",").split(",") if x.strip()}
        except OSError:
            sib = {c}
        if sib & contended:
            continue
        out.append(c)
    return out


@pytest.mark.timeout(6 * 3600)
def test_hw3_stall(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import hw2_sampler as HS
    from models.demos.deepseek_v41_flash_d_p.tests.perf import hw3_mmio as HM
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import engram as EG
    from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as EHC
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide
    from models.demos.deepseek_v41_flash_d_p.tt import host_clamp as HC
    from models.demos.deepseek_v41_flash_d_p.tt import ids_read as IDR
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(importlib.import_module(L.__name__))
    HM = importlib.reload(importlib.import_module(HM.__name__))
    importlib.import_module(
        "models.demos.deepseek_v41_flash_d_p.tt.worker_repin"
    )  # (DS41-547: rebinds tt.worker_repin)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)

    cases = _env_list("HW3_CASES", ["4x2k", "single"])
    kinds = _env_list("HW3_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("HW3_POS", ["131072"])]
    rounds = int(os.environ.get("HW3_ROUNDS", "21"))
    variants = _env_list("HW3_VARIANTS", ["off", "um", "pm", "p8"])
    levels = _env_list("HW3_LEVELS", ["chunk", "layer"])
    seed = int(os.environ.get("HW3_SEED", "53"))
    thr_us = float(os.environ.get("HW3_THR_US", "20"))
    npieces = int(os.environ.get("HW3_PIECES", "8"))
    assert set(variants) <= {"off", "um", "pm", "p8", "wk", "wkum", "rpoff", "rpon"}, variants
    assert not ({"rpoff", "rpon"} & set(variants) and {"wk", "wkum"} & set(variants)), "rpoff / rpon do not mix with wk"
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
    HC.ensure()  # (the process's HOST_UCLAMP: on, shipped)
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
    main_tid = threading.get_native_id()

    out = os.environ.get("HW3_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/hw3/hw3.json.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    hook = HM.Hook(os.path.dirname(out), main_tid, thr_us=thr_us)

    # ------------------------------------------------------------------ upload scheduling (the candidates)
    class Mode:
        v = "off"
        q = collections.deque()  # (host, dev) the engram threads left for the main thread

    o_copy = EG._COPY_TO_DEVICE
    eng = []  # (name, native tid, t_in ms, t_out ms, extra)
    nup = [0]

    def copy_now(host, dev):
        """One upload (piece), stamped: host interval, and at the layer level a device stamp before and after it."""
        if not rec.on:
            return o_copy(host, dev)
        k = nup[0]
        nup[0] += 1
        dev_st = rec.level == "layer"
        if dev_st:
            rec.stamp(f"u<{k}")
        t = rec.now()
        try:
            return o_copy(host, dev)
        finally:
            t1 = rec.now()
            if dev_st:
                rec.stamp(f"u>{k}")
            try:
                vol = int(dev.volume())
            except Exception:  # noqa: BLE001
                vol = None
            eng.append(("h2d", threading.get_native_id(), t, t1, (k, vol)))

    def copy(host, dev):
        if Mode.v in ("um", "pm", "wkum") and threading.get_native_id() != main_tid:
            Mode.q.append((host, dev))  # (the main thread enqueues it: flush)
            return None
        return copy_now(host, dev)

    def flush(one: bool = False) -> None:
        """Main thread: the pending uploads (``one``: the oldest only)."""
        while Mode.q:
            host, dev = Mode.q.popleft()
            copy_now(host, dev)
            if one:
                return

    monkeypatch.setattr(EG, "_COPY_TO_DEVICE", copy)
    o_pieces = EG.TtEngramRows.upload_pieces

    def upload_pieces(self, s, single=False):
        p = o_pieces(self, s, single)
        if Mode.v in ("pm", "p8") and p > 1:
            q = s // int(self.mesh.get_num_devices())
            if q % (32 * npieces) == 0:
                return npieces
        return p

    monkeypatch.setattr(EG.TtEngramRows, "upload_pieces", upload_pieces)

    # ------------------------------------------------------------------ instrumentation
    undo = []

    def layer_before(a):
        rec.layer, rec.sec = int(a[0]), None
        if Mode.q:
            flush(one=Mode.v == "pm")
        if rec.level != "chunk":
            rec.stamp(f"L{int(a[0])}")

    def embed_before(a):
        rec.layer, rec.sec = -1, None
        if rec.level != "chunk":
            rec.stamp("embed")

    undo.append(_wrap(model, "layer", layer_before, rec, lambda a: f"L{int(a[0])}"))
    undo.append(_wrap(model, "embed", embed_before, rec, "embed"))
    for name in ("wait_engram", "begin_packed", "begin_chunk", "end_packed"):
        if hasattr(model, name):
            undo.append(_wrap(model, name, None, rec, name))
    o_wait = model._wait_job

    def wait_job(layer):
        had = model.engram_times.get(layer)
        o_wait(layer)
        flush()  # (the rows' consumer: every pending upload before it)
        t = model.engram_times.get(layer)
        if rec.on and t is not None and t is not had:
            rec.jobs.append((int(layer), rec.now(), {k: v for k, v in t.items() if isinstance(v, (int, float, tuple))}))

    model._wait_job = wait_job
    undo.append(lambda: model.__dict__.pop("_wait_job", None))
    o_wait_engram = model.wait_engram

    def stamped(fn, name):
        def g(*a, **k):
            if not rec.on:
                return fn(*a, **k)
            t = rec.now()
            try:
                return fn(*a, **k)
            finally:
                eng.append((name, threading.get_native_id(), t, rec.now(), None))

        g.__wrapped__ = fn
        return g

    for name in ("fill_tp", "fill_tp_lanes", "fill_tp_glued", "stage_tp_glued", "stage_tp"):
        if hasattr(EG.TtEngramRows, name):
            monkeypatch.setattr(EG.TtEngramRows, name, stamped(getattr(EG.TtEngramRows, name), name))
    for name in ("fill_job", "glued_job"):
        monkeypatch.setattr(EHC, name, stamped(getattr(EHC, name), name))
    monkeypatch.setattr(IDR.PendingIds, "wait", stamped(IDR.PendingIds.wait, "chain_wait"))
    for name in ("_chain_job", "_after_chain"):
        fn = TtDS41Model.__dict__[name].__func__
        setattr(model, name, stamped(fn, name))
        undo.append(lambda name=name: model.__dict__.pop(name, None))
    o_submit = model._submit_pending

    def submit_pending():
        if rec.on and model._engram_pending:
            eng.append(("submit", threading.get_native_id(), rec.now(), rec.now(), sorted(model._engram_pending)))
        return o_submit()

    model._submit_pending = submit_pending
    undo.append(lambda: model.__dict__.pop("_submit_pending", None))
    for name in ("_host_ids_packed",):
        if hasattr(runtime, name):
            undo.append(_wrap(runtime, name, None, rec, name))
    del o_wait_engram

    # ------------------------------------------------------------------ chips: mesh order -> /dev/tenstorrent/N -> root complex
    dev_ids = [int(d) for d in mesh_device.get_device_ids()]
    pcie = {}
    for d in dev_ids:
        try:
            pcie[d] = int(ttnn.GetPCIeDeviceID(d))
        except Exception:  # noqa: BLE001
            pcie[d] = -1
    workers = HS.pinned_workers()
    contended = busy_foreign_cpus()
    wcpus = {c for c, _ in workers}
    moves = {}
    if contended:
        free = free_cpus(contended, wcpus)
        for (c, t), dst in zip([(c, t) for c, t in workers if c in contended], free):
            moves[t] = (c, dst)

    def repin(on: bool) -> None:
        for t, (c, dst) in moves.items():
            try:
                os.sched_setaffinity(t, (dst,) if on else (c,))
            except OSError:
                pass

    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "b2b_n": n,
            "rounds": rounds,
            "variants": variants,
            "levels": levels,
            "pieces": npieces,
            "ghz": ghz,
            "seed": seed,
            "thr_us": thr_us,
            "keep_us": KEEP_US,
            "device_ids": dev_ids,
            "pcie": {str(k): v for k, v in pcie.items()},
            "root": {str(v): _root_complex(v) for v in pcie.values()},
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "main_tid": main_tid,
            "workers": workers,
            "host_uclamp": HC.applied(),
            "contended": sorted(contended),
            "moves": {str(t): v for t, v in moves.items()},
            "patched": hook.patched,
        }
    }
    with open(out + ".maps", "w") as f:
        f.write(open("/proc/self/maps").read())
    report["meta"]["maps"] = out + ".maps"

    def dump():
        with gzip.open(out, "wt") as f:
            json.dump(report, f, default=str)

    # ------------------------------------------------------------------ the chunks (HW.2's Cell)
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

    def keep(recs, t0_ns):
        """The run's hook records: those >= KEEP_US (fetch-queue: the store >= KEEP_US too), times in ms from t0."""
        kind = recs["kind"]
        big = (recs["dur"] >= KEEP_US * 1e3) | ((kind == 5) & (recs["x"] >= KEEP_US * 1e3))
        r = recs[big]
        return {
            "t": np.round((r["t"].astype(np.int64) - t0_ns) / 1e6, 4),
            "dur": r["dur"],
            "tid": r["tid"],
            "a": r["a"],
            "b": r["b"],
            "kind": r["kind"].astype(np.uint8),
            "x": r["x"],
        }

    def one(cell, variant, level):
        if variant not in ("rpoff", "rpon"):
            return one_(cell, variant, level)
        WR = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.worker_repin")  # (DS41-547)

        with _pc.switch("HOST_WORKER_REPIN", "on" if variant == "rpon" else "off"):
            x, kept = one_(cell, variant, level)
            x["repin"] = {"applied": WR.applied(), "moves": {str(t): v for t, v in WR.moves().items()}}
            assert WR.applied() == ("on" if variant == "rpon" else "off"), (variant, WR.applied())
        return x, kept

    def one_(cell, variant, level):
        plan, base = cell.plan()
        cell.run += 1
        Mode.v = variant
        Mode.q.clear()
        repin(variant in ("wk", "wkum"))
        try:
            inp, call = cell.make(*plan[0][:3])
            try:
                call()  # the real previous chunk, untimed
                model.sync()
            finally:
                ttnn.deallocate(inp)
            work = [cell.make(*p[:3]) + (p[3],) for p in plan[1:]]  # (the engine's H2D: before the clock)
            calls = []
            del eng[:]
            nup[0] = 0
            try:
                model.sync()
                ticks0 = HS.cpu_ticks()
                self_ru0 = resource.getrusage(resource.RUSAGE_SELF)
                hook.drain()
                sch0 = sched()
                rec.start(level)
                t0 = rec.t0
                t0_ns = int(t0 * 1e9)
                hook.enable(True)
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
                hook.enable(False)
                sch1 = sched()
                if level != "chunk":
                    rec.stamp("fin")  # (the device idle: the second anchor of the chip clocks)
                    model.sync()
                rec.on = False
                self_ru1 = resource.getrusage(resource.RUSAGE_SELF)
                ticks1 = HS.cpu_ticks()
            finally:
                rec.on = False
                hook.enable(False)
                for inp, *_ in work:
                    ttnn.deallocate(inp)
        finally:
            assert not Mode.q, "an upload left unflushed"
            Mode.v = "off"
            repin(False)
        recs, over, totals = hook.drain()
        clocks = st.read()
        slots = [x[2] for x in rec.stamps]
        dticks = {}
        for tid, (u, sy, cpu, mn, mj) in ticks1.items():
            u0, s0, _, mn0, mj0 = ticks0.get(tid, (u, sy, cpu, mn, mj))
            if u - u0 or sy - s0:
                dticks[str(tid)] = (u - u0, sy - s0, cpu, mn - mn0, mj - mj0)
        fq = recs[recs["kind"] == 5]
        iq = recs[recs["kind"] == 8]
        return {
            "variant": variant,
            "level": level,
            "base": base,
            "t0_ns": t0_ns,
            "wall": round(wall, 3),
            "per_chunk": round(wall / n, 3),
            "t_end": t_end,
            "calls": calls,
            "stamps": [(a, b) for a, b, _ in rec.stamps],
            "clk": [[int(c[i]) for i in slots] for c in clocks],
            "host": list(rec.host),
            "jobs": list(rec.jobs),
            "eng": list(eng),
            "ticks": dticks,
            "sched": {
                str(t): (v[0] - sch0[t][0], v[1] - sch0[t][1]) for t, v in sch1.items() if t in sch0 and v != sch0[t]
            },
            "totals": totals,
            "overflow": bool(over),
            "nrec": int(len(recs)),
            "proc_ru": [
                round((self_ru1.ru_utime - self_ru0.ru_utime) * 1e3, 2),
                round((self_ru1.ru_stime - self_ru0.ru_stime) * 1e3, 2),
                self_ru1.ru_nvcsw - self_ru0.ru_nvcsw,
                self_ru1.ru_nivcsw - self_ru0.ru_nivcsw,
            ],
        }, (keep(recs, t0_ns), fq, iq, t0_ns)

    rng = random.Random(seed)
    builds_max = 0
    t_all = time.time()
    try:
        groups = []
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
                warm = {}
                for lab, cell, v in units:
                    ws_ = []
                    e = cache_entries(mesh_device)
                    for _ in range(WARM_MAX):
                        ws_.append(one(cell, v, "layer")[0]["wall"])
                        e2 = cache_entries(mesh_device)
                        if len(ws_) >= 2 and (e2 is None or e2 == e):
                            break
                        e = e2
                    else:
                        raise AssertionError(f"{key} {lab}: not warm after {WARM_MAX} runs")
                    warm[lab] = ws_
                e0 = cache_entries(mesh_device)
                runs, npz = [], {}
                misses_allowed(mesh_device, False)
                try:
                    for r in range(rounds):
                        level = levels[r % len(levels)]
                        for k, (lab, cell, v) in enumerate(rng.sample(units, len(units))):
                            x, (kept, fq, iq, t0_ns) = one(cell, v, level)
                            x.update(round=r, order=k, variant=lab, h=cell.h)
                            j = len(runs)
                            for f_, arr in kept.items():
                                npz[f"{j}_k_{f_}"] = arr
                            # every fetch-queue store and push: t (us from t0), tid, address / this, store ns, bytes
                            npz[f"{j}_fq_t"] = ((fq["t"].astype(np.int64) - t0_ns) // 1000).astype(np.int32)
                            npz[f"{j}_fq_tid"] = fq["tid"]
                            npz[f"{j}_fq_a"] = fq["b"]
                            npz[f"{j}_fq_x"] = fq["x"]
                            npz[f"{j}_iq_t"] = ((iq["t"].astype(np.int64) - t0_ns) // 1000).astype(np.int32)
                            npz[f"{j}_iq_tid"] = iq["tid"]
                            npz[f"{j}_iq_this"] = iq["a"]
                            npz[f"{j}_iq_n"] = iq["b"].astype(np.uint32)
                            runs.append(x)
                finally:
                    misses_allowed(mesh_device, True)
                e1 = cache_entries(mesh_device)
            nb = -1 if e0 is None or e1 is None else e1 - e0
            builds_max = max(builds_max, nb)
            cell_out = out.replace(".json.gz", "") + "." + key.replace("|", "_") + ".json.gz"
            with gzip.open(cell_out, "wt") as f:
                json.dump(
                    {"warm": warm, "runs": runs, "builds": nb, "base0": {lab: c.base0 for lab, c, _ in units}},
                    f,
                    default=str,
                )
            np.savez_compressed(cell_out.replace(".json.gz", ".npz"), **npz)
            report[key] = {"file": cell_out, "builds": nb}
            med = {}
            for lab, _, _ in units:
                xs = sorted(x["per_chunk"] for x in runs if x["variant"] == lab and x["level"] == "chunk")
                med[lab] = xs[len(xs) // 2] if xs else 0.0
            print(
                f"HW3 {key}: per-chunk wall medians (chunk level) "
                + ", ".join(f"{v} {m:.2f}" for v, m in med.items())
                + f" ms ({rounds} rounds), builds {nb}",
                flush=True,
            )
            report["meta"]["smm"] = {str(k): v for k, v in hook.smm().items()}
            dump()
    finally:
        Mode.v = "off"
        repin(False)
        hook.enable(False)
        hook.close()
        for u in reversed(undo):
            u()
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        gc.collect()
        dump()
    print(f"HW3 -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("hw3_out", out)
    assert builds_max <= 0, f"program builds after warm-up: {builds_max}"

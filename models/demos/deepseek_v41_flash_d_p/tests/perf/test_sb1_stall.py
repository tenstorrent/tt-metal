# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SB.1 (OWNER 2026-12-07, measurement only): did a host-threading change since 12-04 start the host stalls?

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode; the gate's packed walls env). The chunks are the
ladder's steady back-to-back ones (HW.2's probe, tests/perf/test_hw2_stall.py): the serving entry (prefill_packed /
prefill_chunk, acks off), every engine input made before the clock, the real previous chunk synced and untimed, then
LADDER_B2B_N chunks at base + j x len. Two modes of the same chunks:
    b2b    no sync between the chunks, one at the end (the ladder's steady wall: run / N);
    sync   a sync after every chunk (each chunk's own wall).
Variants (SB1_VARIANTS; the call-time switches of the host-threading changes since 12-04, whole run incl. the untimed
previous chunk, whose begin applies HOST_UCLAMP / HOST_WORKER_REPIN):
    def    today's defaults;
    ida    IDS_READ_ASYNC=off (HS.2 / HS.3: the blocking ids read, the engram jobs as before HS.3; HOST_SETUP_CPP has
           no effect then);
    cpp    HOST_SETUP_CPP=off (HS.4);
    uc     HOST_UCLAMP=off (UC.1);
    rp     HOST_WORKER_REPIN=off (WR.1);
    old    all four off (the host path of 12-04).
Per (case, history) group every round runs each (variant, mode) once in a seeded random order (SB1_SEED). Recorded per
run: walls, each chunk's host call, the switch path counters (PendingIds made / start_setup), the main thread's rusage,
gc, and the box before / after: MemAvailable, swap used, the driver's unaccounted memory (core/hostmem.unaccounted),
PSI some / full totals (memory, cpu, io), vmstat swap-ins / -outs / major faults. Raw -> SB1_OUT (json.gz); tables:
tests/perf/sb1_tables.py.

    BRINGUP_CHUNK=8192 <the walls env> SB1_POS=131072,1024000 SB1_CASES=4x2k,single SB1_ROUNDS=21 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sb1_stall.py
"""

from __future__ import annotations

import gc
import gzip
import importlib
import json
import os
import random
import resource
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import hostmem, metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, misses_allowed
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(importlib.import_module(_pc.__name__))  # (DS41-547)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "SB1_POS",
    "SB1_CASES",
    "SB1_ROUNDS",
    "SB1_VARIANTS",
    "SB1_MODES",
    "SB1_OUT",
    "SB1_SEED",
    "LADDER_B2B_N",
)
BATCH_POS_VARS = ("SB1_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096
WARM_MAX = 12
SWITCHES = ("IDS_READ_ASYNC", "HOST_SETUP_CPP", "HOST_UCLAMP", "HOST_WORKER_REPIN")
VARIANTS = {
    "def": {},
    "ida": {"IDS_READ_ASYNC": "off"},
    "cpp": {"HOST_SETUP_CPP": "off"},
    "uc": {"HOST_UCLAMP": "off"},
    "rp": {"HOST_WORKER_REPIN": "off"},
    "old": {k: "off" for k in SWITCHES},
}


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _psi() -> dict:
    out = {}
    for r in ("memory", "cpu", "io"):
        try:
            with open(f"/proc/pressure/{r}") as f:
                for line in f:
                    kind, *kv = line.split()
                    out[f"{r}_{kind}"] = int(dict(x.split("=") for x in kv)["total"])
        except OSError:
            pass
    return out


def _vmstat() -> dict:
    keep = ("pswpin", "pswpout", "pgmajfault", "compact_stall", "allocstall_normal", "allocstall_movable")
    out = {}
    with open("/proc/vmstat") as f:
        for line in f:
            k, v = line.split()
            if k in keep:
                out[k] = int(v)
    return out


def box() -> dict:
    """The box's memory state now (GiB) and its counters (PSI us, vmstat pages / events)."""
    mi = hostmem.meminfo()
    gib = 1 << 30
    return {
        "avail": round(mi.get("MemAvailable", 0) / gib, 2),
        "swap_used": round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / gib, 2),
        "unacc": hostmem.unaccounted(mi),
        "psi": _psi(),
        "vm": _vmstat(),
    }


@pytest.mark.timeout(6 * 3600)
def test_sb1_stall(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, Segment

    L = importlib.reload(L)
    HC = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.host_clamp")
    WR = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.worker_repin")
    IDR = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.ids_read")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cases = _env_list("SB1_CASES", ["4x2k", "single"])
    pos = [int(x) for x in _env_list("SB1_POS", ["131072", "1024000"])]
    rounds = int(os.environ.get("SB1_ROUNDS", "21"))
    variants = _env_list("SB1_VARIANTS", list(VARIANTS))
    modes = _env_list("SB1_MODES", ["b2b", "sync"])
    seed = int(os.environ.get("SB1_SEED", "71"))
    assert set(variants) <= set(VARIANTS) and set(modes) <= {"b2b", "sync"}, (variants, modes)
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

    # the switches' paths, counted (proof each variant reaches its code)
    cnt = {"pending": 0, "setup": 0}
    o_init, o_setup = IDR.PendingIds.__init__, IDR.PendingIds.start_setup

    def p_init(self, *a, **k):
        cnt["pending"] += 1
        return o_init(self, *a, **k)

    def p_setup(self, *a, **k):
        cnt["setup"] += 1
        return o_setup(self, *a, **k)

    monkeypatch.setattr(IDR.PendingIds, "__init__", p_init)
    monkeypatch.setattr(IDR.PendingIds, "start_setup", p_setup)
    gcs = []

    def gc_cb(phase, info):
        if phase == "stop":
            gcs.append(info.get("generation"))

    gc.callbacks.append(gc_cb)

    class Cell:
        def __init__(self, case, h):
            self.case, self.h = case, h
            self.single = case == "single"
            self.lens = (CHUNK,) if self.single else L.CASES[case]
            self.nseg = len(self.lens)
            self.it = 0
            self.base = L.b2b_base(h, max(self.lens), n, top)

        def make(self, start_of):
            if self.single:
                s = start_of(0)
                toks = text[s : s + CHUNK]
                pay = R.server_payload(toks.tolist(), s, s + CHUNK, chunk=CHUNK, sp=sp)
                inp = C.payload_tensor(mesh_device, pay)

                def call(inp=inp, s=s):
                    saved = model.state
                    try:
                        runtime.prefill_chunk(inp, kv, slot_id=0, actual_start=s, actual_end=s + CHUNK)
                    finally:
                        model.state = saved  # DS41-359

                return inp, call
            order = [(k + self.it) % self.nseg for k in range(self.nseg)]
            self.it += 1
            segs, ids = [], []
            for k in order:
                s = start_of(k)
                segs.append(Segment(k, s, s + self.lens[k], None))
                o = k * SHIFT + s
                ids.append(text[o : o + self.lens[k]].long())
            desc = ChunkDescriptor.packed(CHUNK, segs)
            inp = runtime.make_packed_input(desc, ids)

            def call(inp=inp, desc=desc):
                runtime.prefill_packed(inp, kv, desc, acks=False)

            return inp, call

        def plan(self):
            b, lens = self.base, self.lens
            return [lambda k: b - lens[k]] + [lambda k, j=j: b + j * lens[k] for j in range(n)]

    def one(cell, variant, mode):
        with ExitStack() as es:
            for k, v in VARIANTS[variant].items():
                es.enter_context(_pc.switch(k, v))
            plan = cell.plan()
            inp, call = cell.make(plan[0])
            try:
                call()  # the real previous chunk, untimed (its begin applies HOST_UCLAMP / HOST_WORKER_REPIN)
                model.sync()
            finally:
                ttnn.deallocate(inp)
            exp = {k: VARIANTS[variant].get(k, "on") for k in SWITCHES}
            assert HC.applied() == exp["HOST_UCLAMP"], (variant, HC.applied())
            assert WR.applied() == exp["HOST_WORKER_REPIN"] or WR._STATE["failed"], (variant, WR.applied())
            work = [cell.make(p) for p in plan[1:]]
            b0 = box()
            c0 = dict(cnt)
            del gcs[:]
            ru0 = resource.getrusage(resource.RUSAGE_THREAD)
            calls, chunk_walls = [], []
            try:
                model.sync()
                t0 = time.perf_counter()
                for _, c in work:
                    a = time.perf_counter()
                    c()
                    r = time.perf_counter()
                    if mode == "sync":
                        model.sync()
                    e = time.perf_counter()
                    calls.append((round((a - t0) * 1e3, 3), round((r - t0) * 1e3, 3)))
                    chunk_walls.append(round((e - a) * 1e3, 3))
                model.sync()
                wall = (time.perf_counter() - t0) * 1e3
            finally:
                for i, _ in work:
                    ttnn.deallocate(i)
            ru1 = resource.getrusage(resource.RUSAGE_THREAD)
            b1 = box()
            paths = {k: cnt[k] - c0[k] for k in cnt}
        # every variant reaches its path: PendingIds a chunk with IDS_READ_ASYNC on; start_setup with HOST_SETUP_CPP too
        if exp["IDS_READ_ASYNC"] == "on":
            assert paths["pending"] >= n, (variant, paths)
            assert (paths["setup"] >= n) == (exp["HOST_SETUP_CPP"] == "on"), (variant, paths)
        else:
            assert paths["pending"] == 0, (variant, paths)
        return {
            "variant": variant,
            "mode": mode,
            "wall": round(wall, 3),
            "per_chunk": round(wall / n, 3),
            "chunks": chunk_walls,
            "calls": calls,
            "paths": paths,
            "gc": list(gcs),
            "ru": [
                round((ru1.ru_utime - ru0.ru_utime) * 1e3, 2),
                round((ru1.ru_stime - ru0.ru_stime) * 1e3, 2),
                ru1.ru_minflt - ru0.ru_minflt,
                ru1.ru_majflt - ru0.ru_majflt,
                ru1.ru_nvcsw - ru0.ru_nvcsw,
                ru1.ru_nivcsw - ru0.ru_nivcsw,
            ],
            "box0": {k: b0[k] for k in ("avail", "swap_used", "unacc")},
            "box1": {k: b1[k] for k in ("avail", "swap_used", "unacc")},
            "psi": {k: b1["psi"][k] - b0["psi"][k] for k in b1["psi"] if k in b0["psi"]},
            "vm": {k: b1["vm"][k] - b0["vm"][k] for k in b1["vm"] if k in b0["vm"]},
        }

    out = os.environ.get("SB1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/sb1/sb1.json.gz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "b2b_n": n,
            "rounds": rounds,
            "variants": {v: VARIANTS[v] for v in variants},
            "modes": modes,
            "seed": seed,
            "head": os.popen("git rev-parse --short=11 HEAD").read().strip(),
            "busy_foreign_cpus": sorted(WR.busy_foreign_cpus()),
            "repin_moves": {str(k): v for k, v in WR.moves().items()},
            "box_start": box(),
            "t_start": time.time(),
        }
    }

    def dump():
        with gzip.open(out, "wt") as f:
            json.dump(report, f, default=str)

    rng = random.Random(seed)
    builds_max = 0
    t_all = time.time()
    try:
        for h in pos:
            for case in cases:
                cell = Cell(case, h)
                key = f"{case}|{h}"
                units = [(v, m) for v in variants for m in modes]
                with ExitStack() as es:
                    if not cell.single:
                        es.enter_context(packed("on"))
                        es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                    warm = {}
                    for v, m in units:
                        ws, e = [], cache_entries(mesh_device)
                        for _ in range(WARM_MAX):
                            ws.append(one(cell, v, m)["wall"])
                            e2 = cache_entries(mesh_device)
                            if len(ws) >= 2 and (e2 is None or e2 == e):
                                break
                            e = e2
                        else:
                            raise AssertionError(f"{key} {v} {m}: not warm after {WARM_MAX} runs")
                        warm[f"{v}|{m}"] = ws
                    e0 = cache_entries(mesh_device)
                    runs = []
                    misses_allowed(mesh_device, False)
                    try:
                        for r in range(rounds):
                            for k, (v, m) in enumerate(rng.sample(units, len(units))):
                                x = one(cell, v, m)
                                x.update(round=r, order=k, t=time.time())
                                runs.append(x)
                    finally:
                        misses_allowed(mesh_device, True)
                    e1 = cache_entries(mesh_device)
                nb = -1 if e0 is None or e1 is None else e1 - e0
                builds_max = max(builds_max, nb)
                report[key] = {"warm": warm, "runs": runs, "builds": nb, "base": cell.base}
                med = {}
                for v, m in units:
                    xs = sorted(x["per_chunk"] for x in runs if x["variant"] == v and x["mode"] == m)
                    med[f"{v}|{m}"] = xs[len(xs) // 2]
                print(
                    f"SB1 {key}: per-chunk medians "
                    + ", ".join(f"{u} {w:.2f}" for u, w in med.items())
                    + f", builds {nb}",
                    flush=True,
                )
                dump()
    finally:
        gc.callbacks.remove(gc_cb)
        HC.ensure()
        WR.ensure()
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        report["meta"]["box_end"] = box()
        dump()
    print(f"SB1 -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("sb1_out", out)
    assert builds_max <= 0, f"program builds after warm-up: {builds_max}"

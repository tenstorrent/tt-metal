# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GE.2 (OWNER 2026-12-04 perf): the single path's gather-engine host work (GATHER_ENGINE_HOST v1 / v2), one load.

The serving entry's single path (runtime.prefill_chunk over slot 0, as test_skip_positions' served entry: the engine
payload made before the clock, no D2H ack), layers 0-20 under DECODER_SKIP=decode, the load's chunk 8192 (the engine
takes single chunks >= SINGLE_GATHER_MIN_CHUNK at histories >= SINGLE_GATHER_ENGINE_MIN_HIST).

Per GE2_POS history x GE2_KINDS kind (steady: write_start = start; resumed: global_write_start = start + 128), each
chunk after the real previous chunk (untimed), per side of GE2_SIDES (``v1``, ``v2``: GATHER_ENGINE_HOST; ``off``:
SINGLE_GATHER_ENGINE=off, the serial prefetch, for context):
- host breakdown (GE2_HOST runs a side): tt/gather_engine.HOST_S by kind (init, table, region, signal, ready, drain,
  load, clear) plus the first pack (SingleEngine._pack) and begin, ms a chunk;
- one cProfile run a side (GE2_CPROF=0 skips): the top host callers by own and cumulative time;
- walls: GE2_WALLS ABBA rounds (v1, v2, v2, v1, ...), median / p10 / p90 a side;
- device: GE2_PROF real-time profiled runs a side: the slowest chip's total and the history_gather section (the
  engine's launches, signals, drains and packs as booked), median;
- output bytes: one run a side with every layer's output digest (layers differing vs the first side: 0 expected);
- program builds after warm-up (cache entries over the timed rounds, every side).
Writes GE2_OUT (json, default /scratch/$USER/ge2/ab.json).

    BRINGUP_CHUNK=8192 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc \\
        DS41_DECODER_SKIP=decode GE2_POS=917504,1024000 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_ge2_host.py
"""

from __future__ import annotations

import cProfile
import hashlib
import importlib
import json
import os
import pstats
import statistics
import time

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "GE2_POS",
    "GE2_KINDS",
    "GE2_SIDES",
    "GE2_WALLS",
    "GE2_HOST",
    "GE2_CPROF",
    "GE2_PROF",
    "GE2_DIGEST",
    "GE2_OUT",
)
BATCH_POS_VARS = ("GE2_POS",)
BATCH_LAYERS = "executed"
REPLAY = 128
SIDE_SETS = {
    "v1": (("GATHER_ENGINE_HOST", "v1"),),
    "v2": (("GATHER_ENGINE_HOST", "v2"),),
    "off": (("SINGLE_GATHER_ENGINE", "off"),),
    # (diagnostic: v1 with a GIL-held host spin, to see which host work lands on the wall)
    "v1+db": (("GATHER_ENGINE_HOST", "v1"),),  # 1 ms in single_gather.begin
    "v1+dr": (("GATHER_ENGINE_HOST", "v1"),),  # 0.2 ms in every region launch
}
_SPIN = {"side": None}


def _spin(ms: float) -> None:
    t = time.perf_counter() + ms / 1e3
    while time.perf_counter() < t:
        pass


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def _q(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class _Side:
    def __init__(self, name):
        from contextlib import ExitStack

        self.st, self.sets, self.name = ExitStack(), SIDE_SETS[name], name

    def __enter__(self):
        for k, v in self.sets:
            self.st.enter_context(_pc.switch(k, v))
        _SPIN["side"] = self.name
        return self

    def __exit__(self, *exc):
        _SPIN["side"] = None
        return self.st.__exit__(*exc)


def _timers(monkeypatch):
    """perf_counter wrappers (always on; cleared a run): SingleEngine._pack and single_gather.begin."""
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine, single_gather

    def wrap(owner, name, label, spin=None):
        orig = getattr(owner, name)

        def fn(*a, **k):
            t = time.perf_counter()
            if spin is not None and _SPIN["side"] == spin[0]:
                _spin(spin[1])
            try:
                return orig(*a, **k)
            finally:
                gather_engine._host(label, t)

        monkeypatch.setattr(owner, name, fn)

    wrap(single_gather.SingleEngine, "_pack", "pack")
    wrap(single_gather, "begin", "begin", ("v1+db", 1.0))
    wrap(gather_engine.Engine, "region", "region_w", ("v1+dr", 0.2))


class Cell:
    def __init__(self, runtime, kv, mesh, layers, h, chunk, resumed, ids):
        self.runtime, self.kv, self.mesh, self.layers = runtime, kv, mesh, layers
        self.h, self.chunk, self.resumed, self.ids = h, chunk, resumed, ids
        self.sp = int(tuple(mesh.shape)[0])

    def run(self, prev: bool, mode: str = "wall", cprof=None) -> dict:
        import torch

        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
        from models.demos.deepseek_v41_flash_d_p.tt import gather_engine, single_gather

        model, chunk = self.runtime.model, self.chunk
        s = self.h - chunk if prev else self.h
        ws = s + REPLAY if (self.resumed and not prev) else None
        pay = R.server_payload(self.ids[s : s + chunk].tolist(), s, s + chunk, chunk=chunk, sp=self.sp)
        inp = C.payload_tensor(self.mesh, pay)
        saved = model.state
        digests = []
        orig_layer = None
        if mode == "digest":
            orig_layer = model.layer

            def dl(i, *a, **k):
                out = orig_layer(i, *a, **k)
                hsh = hashlib.sha1()
                ts = out.tensors() if hasattr(out, "tensors") else ([out] if hasattr(out, "is_allocated") else [])
                for t in ts:
                    for d in ttnn.get_device_tensors(t):
                        hsh.update(ttnn.to_torch(d).contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes())
                digests.append((i, hsh.hexdigest() if ts else None))
                return out

            model.layer = dl
        model.sync()
        if mode == "prof":
            profiler.enable(self.mesh, rt=True)
            profiler.set_layer(None)
            profiler.signpost("chunk_input")
        gather_engine.HOST_S.clear()
        r0 = dict(single_gather.STATS)
        out = {}
        if cprof is not None:
            cprof.enable()
        t0 = time.perf_counter()
        try:
            self.runtime.prefill_chunk(
                inp, self.kv, slot_id=0, actual_start=s, actual_end=s + chunk, global_write_start=ws
            )
            out["host"] = (time.perf_counter() - t0) * 1e3
            model.sync()
            out["wall"] = (time.perf_counter() - t0) * 1e3
            if cprof is not None:
                cprof.disable()
            out["hostbd"] = {k: (round(v[0] * 1e3, 4), v[1]) for k, v in gather_engine.HOST_S.items()}
            out["regions"] = single_gather.STATS["regions"] - r0["regions"]
            out["chunks"] = single_gather.STATS["chunks"] - r0["chunks"]
            if mode == "prof":
                profiler.signpost("end")
                profiler.finish_rt()
                res = profiler.result()
                tot = {}
                for sec, d in res["kernel_ns_dev"].items():
                    for c, ns in d.items():
                        tot[c] = tot.get(c, 0.0) + ns
                out["device"] = max(tot.values()) / 1e6 if tot else 0.0
                out["sections"] = {sec: round(max(d.values()) / 1e6, 3) for sec, d in res["kernel_ns_dev"].items() if d}
            if mode == "digest":
                out["digests"] = digests
                eng = gather_engine._ENG.get((id(self.mesh), "col11"))
                if eng is not None:  # (the piece rows of the table this chunk wrote, chips 0 and n - 1)
                    devs = ttnn.get_device_tensors(eng[1].table)
                    rows = []
                    for d in (devs[0], devs[-1]):
                        t = ttnn.to_torch(d).reshape(-1, gather_engine.TW)[: gather_engine.MAXP]
                        rows.append(hashlib.sha1(t.contiguous().numpy().tobytes()).hexdigest())
                    out["digests"].append(("table", tuple(rows)))
        finally:
            if mode == "prof":
                profiler.disable()
            if orig_layer is not None:
                model.layer = orig_layer
            model.state = saved  # DS41-359
            ttnn.deallocate(inp)
        return out


def _cprof_rows(prof) -> dict:
    st = pstats.Stats(prof)
    rows = []
    for (fn, ln, name), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append((f"{os.path.relpath(fn) if fn.startswith('/') else fn}:{ln}:{name}", nc, tt * 1e3, ct * 1e3))
    rows.sort(key=lambda x: -x[2])
    top_tt = [[a, b, round(c, 3), round(d, 3)] for a, b, c, d in rows[:60]]
    rows.sort(key=lambda x: -x[3])
    top_ct = [[a, b, round(c, 3), round(d, 3)] for a, b, c, d in rows[:150]]
    return {"tottime": top_tt, "cumtime": top_ct}


def _cell(cell, sides, n_walls, n_host, n_cprof, n_prof, digest) -> dict:
    mesh = cell.mesh
    res = {s: {"walls": [], "host": [], "hostbd": [], "device": [], "sections": [], "regions": []} for s in sides}
    for side in sides:
        with _Side(side):

            def one():
                cell.run(True)
                return round(cell.run(False)["wall"], 1)

            res[side]["warm"] = warm_up(mesh, one).get("warm")
            cell.run(True)
            cell.run(False, "prof")  # (the profiler's first run discarded)
    e0 = cache_entries(mesh)
    for _ in range(n_host):
        for side in sides:
            with _Side(side):
                cell.run(True)
                r = cell.run(False)
                res[side]["hostbd"].append(r["hostbd"])
                res[side]["regions"].append(r["regions"])
    for rnd in range(n_walls):
        order = list(sides) if rnd % 2 == 0 else list(sides)[::-1]
        for side in order + order[::-1]:
            with _Side(side):
                cell.run(True)
                r = cell.run(False)
                res[side]["walls"].append(round(r["wall"], 3))
                res[side]["host"].append(round(r["host"], 3))
    for k in range(n_prof):
        for side in sides if k % 2 == 0 else list(sides)[::-1]:
            with _Side(side):
                cell.run(True)
                r = cell.run(False, "prof")
                res[side]["device"].append(round(r["device"], 3))
                res[side]["sections"].append(r["sections"])
    e1 = cache_entries(mesh)
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    if n_cprof:
        for side in sides:
            with _Side(side):
                cell.run(True)
                prof = cProfile.Profile()
                r = cell.run(False, cprof=prof)
                res[side]["cprofile"] = {"wall": round(r["wall"], 2), **_cprof_rows(prof)}
    if digest:
        for side in sides:
            with _Side(side):
                cell.run(True)
                res[side]["digests"] = cell.run(False, "digest")["digests"]
        base = res[sides[0]].get("digests") or []
        for side in sides[1:]:
            d = res[side].get("digests") or []
            res[side]["layers_differing"] = [a[0] for a, b in zip(base, d) if a != b] + (
                ["len"] if len(base) != len(d) else []
            )
    for side in sides:
        r = res[side]
        names = sorted({k for x in r["hostbd"] for k in x})
        secs = sorted({k for x in r["sections"] for k in x})
        r["summary"] = dict(
            wall=_med(r["walls"]),
            wall_p10=_q(r["walls"], 0.1),
            wall_p90=_q(r["walls"], 0.9),
            host=_med(r["host"]),
            device=_med(r["device"]),
            regions=_med(r["regions"]),
            hostbd={k: round(_med([x.get(k, (0.0, 0))[0] for x in r["hostbd"]]), 4) for k in names},
            calls={k: _med([x.get(k, (0.0, 0))[1] for x in r["hostbd"]]) for k in names},
            sections={k: round(_med([x.get(k, 0.0) for x in r["sections"]]), 3) for k in secs},
            layers_differing=r.get("layers_differing"),
        )
    return res


@pytest.mark.timeout(4 * 3600)
def test_ge2_host(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    assert settings.get("DECODER_SKIP") == "decode", "GE.2 measures DECODER_SKIP=decode"
    chunk = int(S.data["target"]["chunk"])
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    pos = [int(x) for x in _env_list("GE2_POS", ["917504", "1024000"])]
    kinds = _env_list("GE2_KINDS", ["steady", "resumed"])
    sides = _env_list("GE2_SIDES", ["v1", "v2"])
    for s in sides:
        assert s in SIDE_SETS, s
    n_walls = int(os.environ.get("GE2_WALLS", "6"))
    n_host = int(os.environ.get("GE2_HOST", "3"))
    n_cprof = int(os.environ.get("GE2_CPROF", "1"))
    n_prof = int(os.environ.get("GE2_PROF", "3"))
    digest = os.environ.get("GE2_DIGEST", "1") != "0"
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(-(-deploy // chunk) * chunk, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", "1")
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, chunk, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    _timers(monkeypatch)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("GE2_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/ge2/ab.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": chunk, "sides": sides, "walls": n_walls, "prof": n_prof}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    builds = 0
    mism = 0
    t_all = time.time()
    try:
        for h in pos:
            ids = PositionGolden(S, h, chunk).tokens()
            for kind in kinds:
                cell = Cell(runtime, kv, mesh_device, layers, h, chunk, kind == "resumed", ids)
                res = _cell(cell, sides, n_walls, n_host, n_cprof, n_prof, digest)
                key = f"single|{kind}|{h}"
                report[key] = res
                builds = max(builds, res["builds"])
                lines = [f"GE2 {key}: builds {res['builds']}"]
                for side in sides:
                    sm = res[side]["summary"]
                    mism += len(sm["layers_differing"] or [])
                    lines.append(
                        f"  {side}: wall {sm['wall']:.2f} (p10 {sm['wall_p10']:.2f} p90 {sm['wall_p90']:.2f}) host "
                        f"{sm['host']:.2f} device {sm['device']:.2f} hg {sm['sections'].get('history_gather', 0.0)} "
                        f"regions {sm['regions']} differing {sm['layers_differing']}\n    host ms {sm['hostbd']} "
                        f"calls {sm['calls']}"
                    )
                    cp = res[side].get("cprofile")
                    if cp:
                        lines.append(
                            "    cprof cum: "
                            + "; ".join(
                                f"{r[0].split('/')[-1]} {r[3]:.2f}"
                                for r in cp["cumtime"]
                                if any(x in r[0] for x in ("gather_engine", "single_gather", "history_gather"))
                            )[:3000]
                        )
                print("\n".join(lines), flush=True)
                dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"GE2 report -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("ge2_ab_out", out)
    metrics.record("ge2_layers_differing", mism)
    assert builds <= 0, f"program builds after warm-up: {builds}"
    assert mism == 0, f"{mism} layer outputs differ between sides"

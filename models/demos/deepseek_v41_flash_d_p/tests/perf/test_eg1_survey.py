# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""EG.1 (OWNER 2026-12-04, investigation): the host launch cost of every ds41 fork op a chunk, on the held model.

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode; BRINGUP_CHUNK=8192 and the gate's packed
switches). Per EG1_CELLS cell (``single|<history>`` the serving entry's single path as tests/perf/test_ge2_host.Cell;
``<case>|<history>`` a packed chunk as tests/perf/test_pk2_send_exposure.Cell, steady) and EG1_SIDES side (``def``:
the shipped defaults; ``eng``: the gather engine at every history, SINGLE_GATHER_ENGINE_MIN_HIST=0 and
GATHER_ENGINE_MIN_HIST=0), EG1_HOST runs (the real previous chunk untimed before each):
- every callable of ``ttnn.bringup.ds41`` and ``ttnn.bringup.ds41.moe_block`` (and the stock CCL entries that exist)
  wrapped by a perf_counter timer: host ms and calls a chunk per (op, caller function), split by span: ``pre`` (before
  layer 0: begin_chunk / begin_packed), ``L0-2`` (layers 0-2, the host-bound span at short histories: KT.1, RS.1),
  ``L3+``; the host ms inside each layer call (model.layer) per layer;
- the gather engine's own host breakdown (tt/gather_engine.HOST_S by kind) and the chunk's host enqueue / wall.
Timing only: nothing is switched but the engine threshold on the ``eng`` side; bytes are not compared here (the A/B
tests do that). Writes EG1_OUT (json, default /scratch/$USER/eg1/survey.json) and prints a table a cell.

    BRINGUP_CHUNK=8192 <the gate's DS41_PACKED_* switches> DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \\
        BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_eg1_survey.py
"""

from __future__ import annotations

import importlib
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("EG1_CELLS", "EG1_SIDES", "EG1_HOST", "EG1_OUT")
BATCH_LAYERS = "executed"
CELLS = (
    "single|131072",
    "single|262144",
    "single|524288",
    "4x2k|131072",
    "4x2k|262144",
    "4x2k|524288",
    "8x1k|131072",
    "8x1k|262144",
    "8x1k|524288",
)
SIDE_SETS = {
    "def": (),
    "eng": (("SINGLE_GATHER_ENGINE_MIN_HIST", "0"), ("GATHER_ENGINE_MIN_HIST", "0")),
    # OP.1: the fabric ops' per-chip programs (before) vs merged mesh programs (FABRIC_PROGRAMS)
    "pc": (("FABRIC_PROGRAMS", "per_chip"),),
    "mesh": (("FABRIC_PROGRAMS", "mesh"),),
}
STOCK_CCL = (
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all_dispatch",
    "all_to_all_combine",
    "point_to_point",
)
STOCK_CCL_EXP = ("all_gather_async", "reduce_scatter_minimal_async", "all_reduce_async")


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _med(xs):
    return statistics.median(xs) if xs else 0.0


class _Side:
    def __init__(self, name):
        from contextlib import ExitStack

        self.st, self.sets = ExitStack(), SIDE_SETS[name]

    def __enter__(self):
        for k, v in self.sets:
            self.st.enter_context(_pc.switch(k, v))
        return self

    def __exit__(self, *exc):
        return self.st.__exit__(*exc)


class Timer:
    """perf_counter wrappers on every ds41 op (active while ``on``); the span from the model.layer wrapper."""

    def __init__(self, monkeypatch):
        import ttnn

        self.on, self.span, self.layer, self.depth = False, "pre", None, 0
        self.ms = defaultdict(float)
        self.n = defaultdict(int)
        self.layer_ms = defaultdict(float)
        targets = [(ttnn.bringup.ds41, "ds41"), (ttnn.bringup.ds41.moe_block, "moe_block")]
        for mod, label in targets:
            for name in dir(mod):
                if name.startswith("_") or name.endswith("_t") or name[0].isupper():
                    continue
                fn = getattr(mod, name)
                if not callable(fn) or isinstance(fn, type) or type(fn).__name__ == "module":
                    continue
                monkeypatch.setattr(mod, name, self._wrap(fn, f"{label}.{name}"))
        for name in STOCK_CCL:
            if hasattr(ttnn, name):
                monkeypatch.setattr(ttnn, name, self._wrap(getattr(ttnn, name), f"ttnn.{name}"))
        for name in STOCK_CCL_EXP:
            if hasattr(ttnn.experimental, name):
                monkeypatch.setattr(
                    ttnn.experimental, name, self._wrap(getattr(ttnn.experimental, name), f"ttnn.experimental.{name}")
                )

    def _wrap(self, fn, label):
        def g(*a, **k):
            if not self.on or self.depth:
                return fn(*a, **k)
            f = sys._getframe(1)
            caller = f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"
            self.depth += 1
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = (time.perf_counter() - t) * 1e3
                self.depth -= 1
                key = (label, caller, self.span)
                self.ms[key] += dt
                self.n[key] += 1

        return g

    def hook_layers(self, model):
        orig = model.layer

        def layer(i, *a, **k):
            if not self.on:
                return orig(i, *a, **k)
            self.span = "L0-2" if int(i) <= 2 else "L3+"  # (kept after the layer: the work up to the next layer)
            t = time.perf_counter()
            try:
                return orig(i, *a, **k)
            finally:
                self.layer_ms[int(i)] += (time.perf_counter() - t) * 1e3

        model.layer = layer
        return orig

    def start(self):
        self.ms.clear()
        self.n.clear()
        self.layer_ms.clear()
        self.span, self.on = "pre", True

    def stop(self) -> dict:
        self.on = False
        return {
            "ops": [[k[0], k[1], k[2], round(v, 4), self.n[k]] for k, v in self.ms.items()],
            "layers": {i: round(v, 4) for i, v in sorted(self.layer_ms.items())},
        }


def _run(cell, kind, prev, timer=None) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_pk2_send_exposure as PK2
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine

    if timer is not None:
        gather_engine.HOST_S.clear()
        timer.start()
    try:
        if kind == "single":
            r = cell.run(prev)
        else:
            r = PK2._run(cell, prev)
    finally:
        tr = timer.stop() if timer is not None else None
    if tr is not None:
        r = dict(r)
        r["timer"] = tr
        r["engine"] = {k: (round(v[0] * 1e3, 4), v[1]) for k, v in gather_engine.HOST_S.items()}
    return r


def _summ(runs: list) -> dict:
    """Medians over the runs: ms and calls a (op, caller, span)."""
    keys = sorted({(o[0], o[1], o[2]) for r in runs for o in r["timer"]["ops"]})
    out = []
    for k in keys:
        ms, n = [], []
        for r in runs:
            hit = [o for o in r["timer"]["ops"] if (o[0], o[1], o[2]) == k]
            ms.append(hit[0][3] if hit else 0.0)
            n.append(hit[0][4] if hit else 0)
        out.append([k[0], k[1], k[2], round(_med(ms), 4), _med(n)])
    out.sort(key=lambda x: -x[3])
    layers = sorted({i for r in runs for i in r["timer"]["layers"]})
    eng = sorted({k for r in runs for k in r["engine"]})
    return {
        "ops": out,
        "layers": {i: round(_med([r["timer"]["layers"].get(i, 0.0) for r in runs]), 3) for i in layers},
        "engine": {
            k: (
                round(_med([r["engine"].get(k, (0.0, 0))[0] for r in runs]), 4),
                _med([r["engine"].get(k, (0, 0))[1] for r in runs]),
            )
            for k in eng
        },
        "host": round(_med([r["host"] for r in runs]), 3),
        "wall": round(_med([r["wall"] for r in runs]), 3),
    }


@pytest.mark.timeout(4 * 3600)
def test_eg1_survey(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_ge2_host as GE2
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_pk2_send_exposure as PK2
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "EG.1 measures DECODER_SKIP=decode"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = _env_list("EG1_CELLS", CELLS)
    sides = _env_list("EG1_SIDES", ["def", "eng"])
    n_host = int(os.environ.get("EG1_HOST", "3"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    cases = sorted({c.split("|")[0] for c in cells if not c.startswith("single")})
    nmax = max([len(L.CASES[c]) for c in cases] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    hmax = max(int(c.split("|")[1]) for c in cells)
    text = PositionGolden(S, (nmax - 1) * PK2.SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    timer = Timer(monkeypatch)
    orig_layer = timer.hook_layers(model)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("EG1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/eg1/survey.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "host_runs": n_host, "sides": sides}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    builds = 0
    t_all = time.time()
    try:
        for name in cells:
            kind, h = name.split("|")[0], int(name.split("|")[1])
            if kind == "single":
                ids = PositionGolden(S, h, CHUNK).tokens()
                cell = GE2.Cell(runtime, kv, mesh_device, layers, h, CHUNK, False, ids)
            else:
                cell = PK2.Cell(runtime, kv, mesh_device, layers, kind, L.CASES[kind], h, text, False)
            res = {}
            ctx = ExitStack()
            if kind != "single":
                ctx.enter_context(packed("on"))
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for side in sides:
                    with _Side(side):

                        def one():
                            _run(cell, kind, True)
                            return round(_run(cell, kind, False)["wall"], 1)

                        warm_up(mesh_device, one)
                e0 = cache_entries(mesh_device)
                for side in sides:
                    runs = []
                    with _Side(side):
                        for _ in range(n_host):
                            _run(cell, kind, True)
                            runs.append(_run(cell, kind, False, timer))
                    res[side] = _summ(runs)
                e1 = cache_entries(mesh_device)
            res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
            builds = max(builds, res["builds"])
            report[name] = res
            for side in sides:
                sm = res[side]
                agg = defaultdict(lambda: [0.0, 0])
                for op, _, span, ms, n in sm["ops"]:
                    agg[(op, span)][0] += ms
                    agg[(op, span)][1] += n
                top = sorted(agg.items(), key=lambda x: -x[1][0])[:25]
                print(
                    f"EG1 {name} {side}: host {sm['host']:.2f} wall {sm['wall']:.2f} builds {res['builds']} engine "
                    f"{sm['engine']}\n  layers {sm['layers']}\n  "
                    + "\n  ".join(f"{op} [{span}] {v[0]:.3f} ms / {v[1]} calls" for (op, span), v in top),
                    flush=True,
                )
            dump()
    finally:
        model.layer = orig_layer
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"EG1 survey -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("eg1_survey_out", out)
    assert builds <= 0, f"program builds after warm-up: {builds}"

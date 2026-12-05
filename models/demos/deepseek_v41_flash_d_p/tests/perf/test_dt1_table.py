# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DT.1 (OWNER 2026-12-04 serving rule): the gather engine's table derived on the device (GATHER_TABLE_SOURCE=device)
vs built on the host (host), on the held model, one load.

BATCH_SHARED (layers 0-20 under DECODER_SKIP=decode; BRINGUP_CHUNK=8192 and the gate's packed switches). Per DT1_CELLS
cell (``single|<history>``: the serving entry's single path, tests/perf/test_ge2_host.Cell; ``<case>|<history>``: a
packed chunk, tests/perf/test_pk2_send_exposure.Cell, steady), at histories where the engine runs (single >=
SINGLE_GATHER_ENGINE_MIN_HIST, packed >= GATHER_ENGINE_MIN_HIST):
- bytes: one chunk with the device side and tt/gather_engine.CHECK on: every derived table read back from every chip
  equals the host-built table of the same chunk (the host path's pieces, built beside it); at least one table a chunk;
- host: DT1_RUNS interleaved pairs (ABBA; the real previous chunk untimed before each): the engine's host breakdown
  (gather_engine.HOST_S: table, init), the chunk's host enqueue and wall;
- builds: 0 program builds after both sides' warm-up.
Writes DT1_OUT (json, default /scratch/$USER/dt1/table.json) and prints a table a cell.

    BRINGUP_CHUNK=8192 <the gate's DS41_PACKED_* switches> DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \\
        BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_dt1_table.py
"""

from __future__ import annotations

import importlib
import json
import os
import statistics
import time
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
BATCH_ITEM_VARS = ("DT1_CELLS", "DT1_RUNS", "DT1_OUT")
BATCH_LAYERS = "executed"
CELLS = ("single|1024000", "single|917504", "8x1k|524288", "4x1792s|1024000", "8x1k|393216")
SIDES = ("host", "device")


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _med(xs):
    return round(statistics.median(xs), 4) if xs else 0.0


def _run(cell, kind, prev) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_pk2_send_exposure as PK2
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine

    gather_engine.HOST_S.clear()
    r = dict(cell.run(prev) if kind == "single" else PK2._run(cell, prev))
    r["engine"] = {k: round(v[0] * 1e3, 4) for k, v in gather_engine.HOST_S.items()}
    return r


@pytest.mark.timeout(3 * 3600)
def test_dt1_table(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_ge2_host as GE2
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_pk2_send_exposure as PK2
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "DT.1 measures DECODER_SKIP=decode"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = _env_list("DT1_CELLS", CELLS)
    n_runs = int(os.environ.get("DT1_RUNS", "6"))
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
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("DT1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/dt1/table.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "runs": n_runs}}
    bad, builds, missing = [], 0, []
    t_all = time.time()
    try:
        for name in cells:
            kind, h = name.split("|")[0], int(name.split("|")[1])
            if kind == "single":
                ids = PositionGolden(S, h, CHUNK).tokens()
                cell = GE2.Cell(runtime, kv, mesh_device, layers, h, CHUNK, False, ids)
            else:
                cell = PK2.Cell(runtime, kv, mesh_device, layers, kind, L.CASES[kind], h, text, False)
            res = {s: {"table": [], "init": [], "host": [], "wall": []} for s in SIDES}
            ctx = ExitStack()
            if kind != "single":
                ctx.enter_context(packed("on"))
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for side in SIDES:
                    with _pc.switch("GATHER_TABLE_SOURCE", side):

                        def one():
                            _run(cell, kind, True)
                            return round(_run(cell, kind, False)["wall"], 1)

                        warm_up(mesh_device, one)
                # bytes: the device side with the host table built beside it, compared on every chip
                with _pc.switch("GATHER_TABLE_SOURCE", "device"):
                    _run(cell, kind, True)
                    gather_engine.CHECK = []
                    try:
                        _run(cell, kind, False)
                        recs = list(gather_engine.CHECK)
                    finally:
                        gather_engine.CHECK = None
                res["check"] = recs
                if not recs:
                    missing.append(name)
                bad += [(name, r) for r in recs if not r["equal"]]
                e0 = cache_entries(mesh_device)
                for i in range(n_runs):
                    order = SIDES if i % 2 == 0 else SIDES[::-1]  # (ABBA)
                    for side in order:
                        with _pc.switch("GATHER_TABLE_SOURCE", side):
                            _run(cell, kind, True)
                            r = _run(cell, kind, False)
                        res[side]["table"].append(r["engine"].get("table", 0.0))
                        res[side]["init"].append(r["engine"].get("init", 0.0))
                        res[side]["host"].append(r["host"])
                        res[side]["wall"].append(r["wall"])
                e1 = cache_entries(mesh_device)
            res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
            builds = max(builds, res["builds"])
            res["median"] = {s: {k: _med(v) for k, v in res[s].items()} for s in SIDES}
            report[name] = res
            m = res["median"]
            print(
                f"DT1 {name}: tables checked {len(recs)} equal {all(r['equal'] for r in recs)} builds {res['builds']}\n"
                + "\n".join(
                    f"  {s:6s} table {m[s]['table']:.3f} init {m[s]['init']:.3f} host {m[s]['host']:.2f} "
                    f"wall {m[s]['wall']:.2f} ms"
                    for s in SIDES
                ),
                flush=True,
            )
            for s in SIDES:
                for k in ("table", "init", "host", "wall"):
                    metrics.record(f"dt1_{s}_{k}_ms_{name.replace('|', '_p')}", m[s][k])
            with open(out, "w") as f:
                json.dump(report, f, default=str)
    finally:
        gather_engine.CHECK = None
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        with open(out, "w") as f:
            json.dump(report, f, default=str)
    print(f"DT1 -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    assert not missing, f"no engine table at {missing}: pick histories the engine takes"
    assert not bad, bad
    assert builds <= 0, f"program builds after warm-up: {builds}"

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""RS.1 (OWNER 2026-12-04 perf, PK.2 fix 5 + OV-121): PACKED_REGION_PREP inline vs ahead on the packed chunk's
gather-hide region switches, one load (the serving runtime's slots, as test_pk2_send_exposure; layers 0-20 under
DECODER_SKIP=decode, PL.3's packed switches).

Per RS1_POS history x RS1_CASES case x RS1_KINDS kind (steady / resumed):
- host breakdown (RS1_HOST runs a side): host ms a chunk of the region-switch work (perf_counter wrappers): the plan
  (Hide._slot), the packs (owned_prepare / owned_tails_prepare), the owned sends (OwnedSend.__call__, of it the geometry
  key: _geom / _geom_fast), Split.region minus its gathers and steps (load + clear + placement), begin_packed, and the
  host time from the chunk's start to the first region;
- walls: RS1_WALLS ABBA rounds (inline, ahead, ahead, inline; the real previous chunk untimed before each), median
  wall and host enqueue a side;
- stamps: RS1_STAMPED runs a side alternated (test_pk2_send_exposure.Probe: per region the switch, exposure, compute);
- program builds after warm-up (cache entries) over the whole cell, both sides.
Writes RS1_OUT (json, default /scratch/$USER/rs1/ab.json).

    BRINGUP_CHUNK=8192 <PL.3's packed switches> RS1_POS=51200,131072,262144 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_rs1_region_prep.py
"""

from __future__ import annotations

import importlib
import json
import os
import statistics
import time
from collections import defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tests.perf import test_pk2_send_exposure as PK2

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("RS1_POS", "RS1_CASES", "RS1_KINDS", "RS1_WALLS", "RS1_STAMPED", "RS1_HOST", "RS1_OUT")
BATCH_POS_VARS = ("RS1_POS",)
BATCH_LAYERS = "executed"
SIDES = ("inline", "ahead")


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def _host_timer(monkeypatch):
    """perf_counter wrappers (active while ``on``): ms and calls a name, and the host offset of the first region."""
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, owned_gather
    from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model

    st = {"on": False, "ms": defaultdict(float), "n": defaultdict(int), "t0": None, "first_region": None, "inner": 0.0}

    def wrap(owner, name, label):
        orig = getattr(owner, name)

        def fn(*a, **k):
            if not st["on"]:
                return orig(*a, **k)
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                st["ms"][label] += (time.perf_counter() - t) * 1e3
                st["n"][label] += 1

        monkeypatch.setattr(owner, name, fn)

    wrap(TtDS41Model, "begin_packed", "begin_packed")
    wrap(gather_hide.Hide, "__init__", "hide_init")
    wrap(gather_hide.Hide, "_slot", "plan(_slot)")
    wrap(history_gather, "owned_prepare", "packs(owned_prepare)")
    wrap(history_gather, "owned_tails_prepare", "packs(owned_tails_prepare)")
    wrap(owned_gather.OwnedSend, "__call__", "owned_send")
    import ttnn

    o_cp = ttnn.bringup.ds41.chunk_program
    o_call = owned_gather.OwnedSend.__call__  # (the timed wrapper above)

    def send(self_, *a, **k):  # (the native call's share of an owned send)
        st["in_send"] = st["on"]
        try:
            return o_call(self_, *a, **k)
        finally:
            st["in_send"] = False

    def cp(*a, **k):
        if not st.get("in_send"):
            return o_cp(*a, **k)
        t = time.perf_counter()
        try:
            return o_cp(*a, **k)
        finally:
            st["ms"]["owned_send.native"] += (time.perf_counter() - t) * 1e3
            st["n"]["owned_send.native"] += 1

    monkeypatch.setattr(owned_gather.OwnedSend, "__call__", send)
    monkeypatch.setattr(ttnn.bringup.ds41, "chunk_program", cp)
    wrap(owned_gather, "_geom", "geom(_geom)")
    wrap(owned_gather, "_geom_fast", "geom(_geom_fast)")
    o_region = gather_hide.Split.region

    def region(self_, gathers, steps, section, **kw):
        if not st["on"]:
            return o_region(self_, gathers, steps, section, **kw)
        t = time.perf_counter()
        if st["first_region"] is None and st["t0"] is not None:
            st["first_region"] = (t - st["t0"]) * 1e3
        inner = [0.0]

        def timed(fn):
            def g(*a, **k):
                t1 = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    inner[0] += time.perf_counter() - t1

            return g

        gs = [(x[0], timed(x[1])) + tuple(x[2:]) for x in gathers]
        ss = [timed(f) for f in steps]
        try:
            return o_region(self_, gs, ss, section, **kw)
        finally:
            st["ms"]["region_own(load+clear+placement)"] += (time.perf_counter() - t - inner[0]) * 1e3
            st["n"]["region_own(load+clear+placement)"] += 1

    monkeypatch.setattr(gather_hide.Split, "region", region)
    return st


def _one(cell, side, mode="wall", probe=None, timer=None):
    with _pc.switch("PACKED_REGION_PREP", side):
        if timer is not None:
            timer["ms"].clear()
            timer["n"].clear()
            timer["first_region"] = None
            timer["t0"] = time.perf_counter()
            timer["on"] = True
        try:
            return PK2._run(cell, False, mode, probe)
        finally:
            if timer is not None:
                timer["on"] = False


def _prev(cell, side):
    with _pc.switch("PACKED_REGION_PREP", side):
        PK2._run(cell, True)


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def _cell(cell, mesh, probe, timer, n_walls, n_st, n_host) -> dict:
    res = {s: {"walls": [], "host": [], "stamped": [], "hostbd": []} for s in SIDES}
    for side in SIDES:  # (each side's programs warm; then the stamps' programs once)

        def one(side=side):
            _prev(cell, side)
            return round(_one(cell, side)["wall"], 1)

        res[side]["warm"] = warm_up(mesh, one).get("warm")
        _prev(cell, side)
        _one(cell, side, "stamps", probe)
    e0 = cache_entries(mesh)
    for _ in range(n_host):
        for side in SIDES:
            _prev(cell, side)
            _one(cell, side, timer=timer)
            res[side]["hostbd"].append(
                {
                    "ms": {k: round(v, 4) for k, v in timer["ms"].items()},
                    "n": dict(timer["n"]),
                    "first_region": timer["first_region"],
                }
            )
    for rnd in range(n_walls):
        for side in (SIDES if rnd % 2 == 0 else SIDES[::-1]) + (SIDES[::-1] if rnd % 2 == 0 else SIDES):
            _prev(cell, side)
            r = _one(cell, side)
            res[side]["walls"].append(round(r["wall"], 3))
            res[side]["host"].append(round(r["host"], 3))
    for rnd in range(n_st):
        for side in SIDES if rnd % 2 == 0 else SIDES[::-1]:
            _prev(cell, side)
            res[side]["stamped"].append(_one(cell, side, "stamps", probe))
    e1 = cache_entries(mesh)
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    for side in SIDES:
        r = res[side]
        hb = r["hostbd"]
        names = sorted({k for x in hb for k in x["ms"]})
        stp = r["stamped"]
        regions = defaultdict(list)
        for x in stp:
            for reg in x["by_region"]:
                regions[reg[0]].append(reg[5])  # (the region's switch ms, worst chip)
        r["summary"] = dict(
            wall=_med(r["walls"]),
            host=_med(r["host"]),
            hostbd={k: round(_med([x["ms"].get(k, 0.0) for x in hb]), 4) for k in names},
            calls={k: _med([x["n"].get(k, 0) for x in hb]) for k in names},
            first_region=_med([x["first_region"] or 0.0 for x in hb]),
            exposed=_med([x["exposed"] for x in stp]),
            serial=_med([x["serial"] for x in stp]),
            switch=_med([x["switch"] for x in stp]),
            n_regions=_med([x["n_regions"] for x in stp]),
            switch_by_region={k: round(_med(v), 4) for k, v in regions.items()},
        )
    return res


@pytest.mark.timeout(4 * 3600)
def test_rs1_region_prep(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cases = _env_list("RS1_CASES", ["4x2k", "4x1792s", "8x1k"])
    kinds = _env_list("RS1_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("RS1_POS", ["51200", "131072", "262144"])]
    n_walls = int(os.environ.get("RS1_WALLS", "6"))
    n_st = int(os.environ.get("RS1_STAMPED", "4"))
    n_host = int(os.environ.get("RS1_HOST", "3"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, (nmax - 1) * PK2.SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    probe = PK2.Probe(monkeypatch)
    timer = _host_timer(monkeypatch)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("RS1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/rs1/ab.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "walls": n_walls, "stamped": n_st, "host": n_host}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    t_all = time.time()
    builds = 0
    try:
        for h in pos:
            for case in cases:
                for kind in kinds:
                    cell = PK2.Cell(runtime, kv, mesh_device, layers, case, L.CASES[case], h, text, kind == "resumed")
                    with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                        res = _cell(cell, mesh_device, probe, timer, n_walls, n_st, n_host)
                    key = f"{case}|{kind}|{h}"
                    report[key] = res
                    builds = max(builds, res["builds"])
                    a, b = res["inline"]["summary"], res["ahead"]["summary"]
                    print(
                        f"RS1 {key}: wall {a['wall']:.2f} -> {b['wall']:.2f} ({b['wall'] - a['wall']:+.2f}) host "
                        f"{a['host']:.2f} -> {b['host']:.2f} first_region {a['first_region']:.2f} -> "
                        f"{b['first_region']:.2f} switch {a['switch']:.3f} -> {b['switch']:.3f} exposed "
                        f"{a['exposed']:.3f} -> {b['exposed']:.3f} regions {a['n_regions']} / {b['n_regions']} builds "
                        f"{res['builds']}\n  inline host {a['hostbd']}\n  ahead  host {b['hostbd']}\n  inline switch "
                        f"{a['switch_by_region']}\n  ahead  switch {b['switch_by_region']}",
                        flush=True,
                    )
                    dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"RS1 report -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("rs1_ab_out", out)
    assert builds <= 0, f"program builds after warm-up: {builds}"

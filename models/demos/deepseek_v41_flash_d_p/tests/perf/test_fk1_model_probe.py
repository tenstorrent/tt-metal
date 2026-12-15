# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""FK.1 probe (F340, model level): the main-rebased forks (update_padded_kv_cache, high_bw_all_gather) vs the committed
ones, on the fewest layers that run them: 0-2 (every layer writes its KV caches with update_padded_kv_cache; the
compressed layers gather their history with high_bw_all_gather), the gate's packed env.

A C++ fork cannot switch in one process: run this once per build with FK1_SIDE=<name> (the held model, one load a
build). Cells FK1M_CELLS (default 4x2k|1024000, 1x8k|1024000, 4x2k|131072) through the serving entry (HS.3's Cell),
both kinds: steady (after the real previous chunk) and resumed (the bounded replay). Per cell and kind:
- bytes: not compared here. The chunk's layer digests are not stable from one run of this test to the next on the
  SAME build and held model (FK.1: rebased vs rebased_b, 3 of 3 layers differ: the state the variable warm-up leaves),
  so a cross-build digest says nothing; FK.1 judges bytes at the op level (tests/perf/test_fk1_probe.py) and by the
  gate's accuracy units;
- walls: FK1M_N rounds: the sync wall and the device-clock end stamp (begin -> end, worst chip), median;
- builds: program-cache entries added after warm-up (must be 0).
JSON /scratch/$USER/fk1/model_probe_<side>.json; metrics fk1m_*.

    BRINGUP_CHUNK=8192 <the gate's packed env> FK1_SIDE=<side> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_model_probe.py   (resident submit)
"""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from pathlib import Path

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("FK1_SIDE", "FK1M_CELLS", "FK1M_N", "FK1M_LAYERS", "FK1M_KINDS")
CELLS = ("4x2k|1024000", "1x8k|1024000", "4x2k|131072")


@pytest.mark.timeout(4 * 3600)
def test_fk1_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    # (DS41-523: import these before anything relies on packed_common's switch)
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

    _pc = P._pc
    side = os.environ.get("FK1_SIDE", "rebased")  # (diagnostic: which build this run measures)
    CHUNK = int(S.data["target"]["chunk"])
    monkeypatch.setattr(P, "CHUNK", CHUNK)
    layers = list(range(int(os.environ.get("FK1M_LAYERS", "3"))))
    cells = P._env_list("FK1M_CELLS", CELLS)
    kinds = P._env_list("FK1M_KINDS", ("steady", "resumed"))
    n_rounds = int(os.environ.get("FK1M_N", "6"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    cases = sorted({c.split("|")[0] for c in cells})
    nmax = max([len(L.CASES[c]) for c in cases] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    saved_state = model.state
    hmax = max(int(c.split("|")[1]) for c in cells)
    text = PositionGolden(S, (nmax - 1) * P.SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    kv = None
    stamps = gather_hide.stamps(mesh_device)
    assert stamps is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, stamps)
    sr = P.StampRec(stamps)
    o_embed = model.embed

    def embed(*a, **k):  # (the device-clock stamp at layer 0's start: StampRec.spans needs it)
        sr("embed")
        return o_embed(*a, **k)

    had_embed = "embed" in model.__dict__
    model.embed = embed
    base = Path(f"/scratch/{os.environ.get('USER', 'x')}/fk1")
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"model_probe_{side}.json"
    others = {p.stem.removeprefix("model_probe_"): json.loads(p.read_text()) for p in base.glob("model_probe_*.json")}
    others.pop(side, None)
    report = {"meta": {"layers": layers, "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz, "side": side}}
    builds = 0
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            if kv is not None:
                SJ._free_kv(runtime, kv)
            kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
            cell = P.Cell(runtime, kv, mesh_device, case, h, text, text)
            ctx = ExitStack()
            ctx.enter_context(P.packed("on"))
            ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for kind in kinds:
                    ws = kind == "resumed"
                    warm_up(mesh_device, lambda: round(P._timed(cell, ws, "sync")["wall"], 1))
                    P._timed(cell, ws, "sync", st=sr)
                    res = {"sync": [], "end": []}
                    e0 = cache_entries(mesh_device)
                    for _ in range(n_rounds):
                        r = P._timed(cell, ws, "sync", st=sr)
                        res["sync"].append(round(r["wall"], 3))
                        res["end"].append(sr.spans(ghz).get("end", 0.0))
                    e1 = cache_entries(mesh_device)
                    nb = -1 if e0 is None or e1 is None else e1 - e0
                    builds = max(builds, nb)
                    m = {k: P._med(res[k]) for k in ("sync", "end")}
                    key = f"{kind}|{name}"
                    report[key] = {**res, "median": m, "builds": nb}
                    tag = f"{kind}_{case}_p{h}"
                    metrics.record(f"fk1m_sync_ms_{side}_{tag}", m["sync"])
                    metrics.record(f"fk1m_end_ms_{side}_{tag}", m["end"])
                    line = f"FK1M {side} {key}: sync {m['sync']:.2f} end {m['end']:.2f} ms; builds {nb}"
                    for o, rec in others.items():
                        if key in rec:
                            om = rec[key]["median"]
                            line += f"; vs {o}: sync {om['sync']:.2f} end {om['end']:.2f}"
                    print(line, flush=True)
                    with open(out, "w") as f:
                        json.dump(report, f, default=str)
    finally:
        if had_embed:
            model.embed = o_embed
        else:
            model.__dict__.pop("embed", None)
        model.state = saved_state
        if kv is not None:
            SJ._free_kv(runtime, kv)
        with open(out, "w") as f:
            json.dump(report, f, default=str)
    metrics.record("fk1m_program_builds", builds)
    assert builds <= 0, f"program builds after warm-up: {builds}"

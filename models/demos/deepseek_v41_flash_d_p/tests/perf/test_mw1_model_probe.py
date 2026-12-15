# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MW.1 probe (F340, model level): INDEXER_BLOCK_TOPK fbm (PB.FBM's compute-kernel maxes + block_max_bf16 + the
chain: the committed default) vs chain (main's block_max_output with MW.1's batched maxima writer + the same chain),
in one load (the held model's snapshot flipped per side; MW1M_SIDES adds two_level), on the fewest layers that run
the changed code: 0-2 (layer 2 is the first plain indexer, the block path at >= 196608 keys packed / 262144 single),
the gate's packed env. IX.4's model probe (tests/perf/test_ix4_model_probe.py) with MW.1's sides and names.

Cells MW1M_CELLS (default 4x2k|1024000, 1x8k|1024000, 4x2k|131072, 1x8k|131072: the same cells as SP.2's model probe,
whose "on" side is the committed code) through the serving entry (HS.3's Cell), both kinds (OV-115): steady (after
the real previous chunk) and resumed (the bounded replay, write_start = start + 128). Per cell and kind:
- bytes: the same chunk once a side, every layer's output (sha1): layers differing from fbm (chain must be 0:
  the same maxima bytes; two_level may differ at score ties);
- walls: MW1M_N rounds, every side once a round in a seeded random order: the sync wall and the device-clock end
  stamp (begin -> end, worst chip), median;
- builds: program-cache entries added after warm-up (must be 0).
Metrics mw1m_*; json MW1M_OUT (default /scratch/$USER/mw1/model_probe.json).

    BRINGUP_CHUNK=8192 <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_mw1_model_probe.py   (resident submit)
"""

from __future__ import annotations

import json
import os
import random
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("MW1M_CELLS", "MW1M_N", "MW1M_OUT", "MW1M_SEED", "MW1M_LAYERS", "MW1M_KINDS", "MW1M_SIDES")
KEY = "INDEXER_BLOCK_TOPK"
# (fbm, the "off" side of the recorded probe, was removed by MW.1 after it: the sides this code has)
# (TK.1 removed the chain: the sides this code has)
SIDES = tuple(
    x
    for x in os.environ.get("MW1M_SIDES", "chain,two_level").split(",")
    if x
    and x
    in __import__("models.demos.deepseek_v41_flash_d_p.tt.settings", fromlist=["settings"]).settings.table[KEY].choices
)
CELLS = ("4x2k|1024000", "1x8k|1024000", "4x2k|131072", "1x8k|131072")


@pytest.mark.timeout(4 * 3600)
def test_mw1_model_probe(mesh_device, monkeypatch):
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
    CHUNK = int(S.data["target"]["chunk"])
    monkeypatch.setattr(P, "CHUNK", CHUNK)
    layers = list(range(int(os.environ.get("MW1M_LAYERS", "3"))))
    cells = P._env_list("MW1M_CELLS", CELLS)
    kinds = P._env_list("MW1M_KINDS", ("steady", "resumed"))
    n_rounds = int(os.environ.get("MW1M_N", "6"))
    rng = random.Random(int(os.environ.get("MW1M_SEED", "1")))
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
    out = os.environ.get("MW1M_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mw1/model_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": layers, "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz, "sides": SIDES}}
    mism_chain, builds = 0, 0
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
                    res = {s: {"sync": [], "end": []} for s in SIDES}
                    for side in SIDES:
                        with _pc.switch(KEY, side):
                            warm_up(mesh_device, lambda: round(P._timed(cell, ws, "sync")["wall"], 1))
                            P._timed(cell, ws, "sync", st=sr)
                    dig = {}
                    for side in SIDES:
                        with _pc.switch(KEY, side):
                            dig[side] = P._timed(cell, ws, "sync", it=0, digest="all")["digests"]
                    diff = {
                        s: sum(1 for x, y in zip(dig[SIDES[0]], dig[s]) if x != y)
                        + abs(len(dig[SIDES[0]]) - len(dig[s]))
                        for s in SIDES
                    }
                    mism_chain += diff.get("chain", 0)
                    e0 = cache_entries(mesh_device)
                    for _ in range(n_rounds):
                        for side in rng.sample(SIDES, len(SIDES)):
                            with _pc.switch(KEY, side):
                                r = P._timed(cell, ws, "sync", st=sr)
                                sp = sr.spans(ghz)
                            res[side]["sync"].append(round(r["wall"], 3))
                            res[side]["end"].append(sp.get("end", 0.0))
                    e1 = cache_entries(mesh_device)
                    nb = -1 if e0 is None or e1 is None else e1 - e0
                    builds = max(builds, nb)
                    m = {s: {k: P._med(res[s][k]) for k in ("sync", "end")} for s in SIDES}
                    report[f"{kind}|{name}"] = {**res, "median": m, "layers_vs_fbm": diff, "builds": nb}
                    tag = f"{kind}_{case}_p{h}"
                    for s in SIDES:
                        metrics.record(f"mw1m_sync_ms_{s}_{tag}", m[s]["sync"])
                        metrics.record(f"mw1m_end_ms_{s}_{tag}", m[s]["end"])
                    print(
                        f"MW1M {kind}|{name}: "
                        + "; ".join(f"{s} sync {m[s]['sync']:.2f} end {m[s]['end']:.2f}" for s in SIDES)
                        + f"; layers differing from fbm {diff} of {len(dig[SIDES[0]])}; builds {nb}",
                        flush=True,
                    )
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
    metrics.record("mw1m_chain_mismatch", mism_chain)
    metrics.record("mw1m_program_builds", builds)
    assert mism_chain == 0, f"MW.1: {mism_chain} layer outputs differ chain vs fbm"
    assert builds <= 0, f"program builds after warm-up: {builds}"

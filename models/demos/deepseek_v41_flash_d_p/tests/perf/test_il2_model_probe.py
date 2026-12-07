# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.2 probe (F340, model level): INDEXER_QK_LOFI_ALL on (the candidate source's and the re-index layers' ring score
as IL.1's transposed exact-LoFi tiles, q chunk 128 at 256 rows) vs off (their HiFi2 score, q chunk 32 / 64), call-time,
both sides in one load, on the fewest layers that run both changed calls: 0-25 (layer 20 the candidate source, 24 a
re-index layer reading its pool; the served runtime's last layer is KV-only, kv_only_last_layer) with DECODER_SKIP=off.
(Under DECODER_SKIP=decode, the shipped serving setting, layers 20-39 never run their indexers in prefill: the
adapter marks every chunk not the request's last; the packed ladder's cells hold layers 0-20 and do not reach it.)

Cells IL2M_CELLS (default single|131072, single|1024000, 4x2k|131072, 4x2k|1024000; the single ones at another chunk
than 8192, e.g. the spec's 5120) through the serving entries
(HS.3's Cell: runtime.prefill_chunk / prefill_packed, steady chunks after their real previous chunk). Per cell:
- bytes: the same chunk once a side, every layer's output (sha1): layers that differ (must be 0);
- walls: IL2M_N rounds, each side once a round in a seeded random order: the sync wall (entry -> sync) and the
  device-clock stamps (begin -> layer 0, begin -> end, worst chip), median;
- builds: program-cache entries added after warm-up (must be 0).
Metrics il2m_*; json IL2M_OUT (default /scratch/$USER/il2/model_probe.json).

    BRINGUP_CHUNK=8192 <the gate's packed env> DS41_DECODER_SKIP=off scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il2_model_probe.py   (resident submit)
"""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IL2M_CELLS", "IL2M_N", "IL2M_OUT", "IL2M_SEED", "IL2M_LAYERS")
KEY = "INDEXER_QK_LOFI_ALL"
SIDES = ("off", "on")
CELLS = ("single|131072", "single|1024000", "4x2k|131072", "4x2k|1024000")


@pytest.mark.timeout(4 * 3600)
def test_il2_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    # (DS41-523: import these before anything relies on packed_common's switch)
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtCandidateIndexer, TtIndexer, TtReindexer
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    _pc = P._pc
    CHUNK = int(S.data["target"]["chunk"])  # (8192: the packed gate's; 5120: the spec's, single cells only)
    monkeypatch.setattr(P, "CHUNK", CHUNK)  # (HS.3's Cell reads its module's CHUNK)
    nl = int(os.environ.get("IL2M_LAYERS", "26"))
    layers = list(range(nl))
    cells = P._env_list("IL2M_CELLS", CELLS if CHUNK == P._pc.CHUNK else [c for c in CELLS if c.startswith("single")])
    n_rounds = int(os.environ.get("IL2M_N", "6"))
    rng = random.Random(int(os.environ.get("IL2M_SEED", "1")))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    if CHUNK != P._pc.CHUNK:  # (the runtime's max_seq is whole chunks: the deployment context at this chunk)
        want = -(-deploy // CHUNK) * CHUNK
    monkeypatch.setitem(S.data["target"], "seq", want)
    cases = sorted({c.split("|")[0] for c in cells if not c.startswith("single")})
    nmax = max([len(L.CASES[c]) for c in cases] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "off":
        model.use_decoder_skip("off")
    kinds = {type(getattr(model.blocks[i], "indexer", None)).__name__ for i in model.layers}
    assert {TtCandidateIndexer.__name__, TtReindexer.__name__} <= kinds, f"the changed kinds are not held: {kinds}"
    # count the changed calls a chunk (the score options the two kinds pass): they must run on every timed chunk
    seen = {"qk": 0, "plain": 0}
    base = TtIndexer.score_qk.fget

    def counted(self):
        r = base(self)
        if isinstance(self, (TtCandidateIndexer, TtReindexer)):
            seen["qk" if r else "plain"] += 1
        return r

    monkeypatch.setattr(TtIndexer, "score_qk", property(counted))
    saved_state = model.state
    hmax = max(int(c.split("|")[1]) for c in cells)
    text = PositionGolden(S, (nmax - 1) * P.SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    kv = None  # (a fresh KV cache a cell: DECODER_SKIP=off refuses a chunk whose window carry another cell overwrote)
    stamps = gather_hide.stamps(mesh_device)
    assert stamps is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, stamps)
    sr = P.StampRec(stamps)
    o_embed = model.embed

    def embed(*a, **k):
        P.MARK["embed"] = time.perf_counter()
        sr("embed")
        return o_embed(*a, **k)

    had_embed = "embed" in model.__dict__
    model.embed = embed
    out = os.environ.get("IL2M_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/il2/model_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {
        "meta": {"layers": layers, "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz, "skip": settings.get("DECODER_SKIP")}
    }
    mism, builds = 0, 0
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            if kv is not None:
                SJ._free_kv(runtime, kv)
            kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
            cell = P.Cell(runtime, kv, mesh_device, case, h, text, text)
            ctx = ExitStack()
            ctx.enter_context(P.packed("off" if cell.single else "on"))
            if not cell.single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                res = {s: {"sync": [], "end": [], "l0": [], "qk": [], "plain": []} for s in SIDES}
                for side in SIDES:
                    with _pc.switch(KEY, side):
                        warm_up(mesh_device, lambda: round(P._timed(cell, False, "sync")["wall"], 1))
                        P._timed(cell, False, "sync", st=sr)
                dig = {}
                for side in SIDES:
                    with _pc.switch(KEY, side):
                        dig[side] = P._timed(cell, False, "sync", it=0, digest="all")["digests"]
                a, b = dig["off"], dig["on"]
                nm = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                mism += nm
                e0 = cache_entries(mesh_device)
                for _ in range(n_rounds):
                    for side in rng.sample(SIDES, len(SIDES)):
                        with _pc.switch(KEY, side):
                            seen["qk"] = seen["plain"] = 0
                            r = P._timed(cell, False, "sync", st=sr)
                            sp = sr.spans(ghz)
                        q = res[side]
                        q["sync"].append(round(r["wall"], 3))
                        q["end"].append(sp.get("end", 0.0))
                        q["l0"].append(sp.get("l0_start", 0.0))
                        q["qk"].append(seen["qk"])
                        q["plain"].append(seen["plain"])
                e1 = cache_entries(mesh_device)
                nb = -1 if e0 is None or e1 is None else e1 - e0
                builds = max(builds, nb)
                m = {s: {k: P._med(res[s][k]) for k in ("sync", "end", "l0")} for s in SIDES}
                calls = {s: (max(res[s]["qk"]), max(res[s]["plain"])) for s in SIDES}
                row = {**res, "median": m, "mismatch": nm, "layers": len(a), "builds": nb, "calls": calls}
                report[f"steady|{name}"] = row
                g_sync = round(m["off"]["sync"] - m["on"]["sync"], 3)
                g_end = round(m["off"]["end"] - m["on"]["end"], 3)
                tag = f"steady_{case}_p{h}"
                metrics.record(f"il2m_sync_gain_ms_{tag}", g_sync)
                metrics.record(f"il2m_end_gain_ms_{tag}", g_end)
                print(
                    f"IL2M steady|{name}: sync {m['off']['sync']:.2f} -> {m['on']['sync']:.2f} (gain {g_sync:+.2f}); "
                    f"device end stamp {m['off']['end']:.2f} -> {m['on']['end']:.2f} (gain {g_end:+.2f}); changed-kind "
                    f"score calls a chunk (transposed, plain) off {calls['off']} on {calls['on']}; layers differing "
                    f"{nm}/{len(a)}; builds {nb}",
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
        if loaded != "off":
            model.use_decoder_skip(loaded)
        with open(out, "w") as f:
            json.dump(report, f, default=str)
    metrics.record("il2m_output_mismatch", mism)
    metrics.record("il2m_program_builds", builds)
    assert mism == 0, f"IL.2: {mism} layer outputs differ off vs on"
    assert builds <= 0, f"program builds after warm-up: {builds}"

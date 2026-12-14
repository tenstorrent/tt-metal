# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SP.2 probe (F340, model level): SDPA_KV_STAGING on (the sparse_sdpa fork's ROW_BFP4 records inside main's KV
staging: main's sampler / planner / cost model decide per call) vs off (every pick from DRAM, SP.1's gathers),
call-time, both sides in one load, on the fewest layers that run the changed call: 0-2 (layer 2 is the first
compressed layer: tt/packed_onecall.sdpa_lanes, ROW_BFP4 + kv_window + kv_lanes), the gate's packed env.

Cells SP2M_CELLS (default 4x2k|131072, 4x2k|1024000, 1x8k|131072) through the serving entry (HS.3's Cell: runtime.prefill_packed,
steady chunks after their real previous chunk). Per cell:
- bytes: the same chunk once a side, every layer's output (sha1): layers that differ (must be 0);
- walls: SP2M_N rounds, each side once a round in a seeded random order: the sync wall and the device-clock stamps
  (begin -> end, worst chip), median;
- builds: program-cache entries added after warm-up (must be 0);
- real picks: the last sdpa_lanes call of the chunk captured (q, lane histories, index, window): per chip the top-k
  picks' locality under main's plan, emulated (test_sp2_sdpa_probe.plan_emulated: staged blocks, share of the picks
  inside them), and the op alone on those inputs, off / on (real-time profiler, slowest chip, SP2M_ITERS calls);
- in the model: the op's own device time a call inside real chunks (its programs in a profiler section), off / on.
Metrics sp2m_*; json SP2M_OUT (default /scratch/$USER/sp2/model_probe.json).

    BRINGUP_CHUNK=8192 <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp2_model_probe.py   (resident submit)
"""

from __future__ import annotations

import json
import os
import random
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("SP2M_CELLS", "SP2M_N", "SP2M_OUT", "SP2M_SEED", "SP2M_LAYERS", "SP2M_ITERS", "SP2M_PROF")
KEY = "SDPA_KV_STAGING"
SIDES = ("off", "on")
CELLS = ("4x2k|131072", "4x2k|1024000", "1x8k|131072")


@pytest.mark.timeout(4 * 3600)
def test_sp2_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import torch

    import ttnn

    # (DS41-523: import these before anything relies on packed_common's switch)
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L  # noqa: F401
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tests.perf.test_sp2_sdpa_probe import plan_emulated
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, packed_glued
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

    _pc = P._pc
    CHUNK = int(S.data["target"]["chunk"])
    monkeypatch.setattr(P, "CHUNK", CHUNK)
    nl = int(os.environ.get("SP2M_LAYERS", "3"))
    layers = list(range(nl))
    cells = P._env_list("SP2M_CELLS", CELLS)
    n_rounds = int(os.environ.get("SP2M_N", "6"))
    iters = int(os.environ.get("SP2M_ITERS", "20"))
    rng = random.Random(int(os.environ.get("SP2M_SEED", "1")))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    cases = sorted({c.split("|")[0] for c in cells})
    nmax = max([len(L.CASES[c]) for c in cases] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    # every call of the changed op a chunk, and the last one's inputs when capturing
    seen = {"calls": 0, "capture": False, "cap": None, "prof": False}
    base = packed_glued.sdpa_lanes

    def counted(att, q_rm, bufs, lane_of_chip, index, window):
        seen["calls"] += 1
        if seen["capture"]:
            seen["cap"] = (att, ttnn.clone(q_rm), list(bufs), list(lane_of_chip), ttnn.clone(index), window)
        if seen["prof"]:  # (the op's own device time inside the real chunk: its programs in section sp2_sdpa)
            profiler.signpost("sp2_sdpa")
        o = base(att, q_rm, bufs, lane_of_chip, index, window)
        if seen["prof"]:
            profiler.signpost("sp2_rest")
        return o

    monkeypatch.setattr(packed_glued, "sdpa_lanes", counted)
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
    grid = max_grid(mesh_device)
    n_cores = grid.x * grid.y
    out = os.environ.get("SP2M_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/sp2/model_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": layers, "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz}}
    mism, builds = 0, 0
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
                res = {s: {"sync": [], "end": [], "calls": []} for s in SIDES}
                for side in SIDES:
                    with _pc.switch(KEY, side):
                        warm_up(mesh_device, lambda: round(P._timed(cell, False, "sync")["wall"], 1))
                        P._timed(cell, False, "sync", st=sr)
                dig = {}
                for side in SIDES:
                    with _pc.switch(KEY, side):
                        seen["capture"] = side == "off"
                        dig[side] = P._timed(cell, False, "sync", it=0, digest="all")["digests"]
                        seen["capture"] = False
                a, b = dig["off"], dig["on"]
                nm = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                mism += nm
                e0 = cache_entries(mesh_device)
                for _ in range(n_rounds):
                    for side in rng.sample(SIDES, len(SIDES)):
                        with _pc.switch(KEY, side):
                            seen["calls"] = 0
                            r = P._timed(cell, False, "sync", st=sr)
                            sp = sr.spans(ghz)
                        q = res[side]
                        q["sync"].append(round(r["wall"], 3))
                        q["end"].append(sp.get("end", 0.0))
                        q["calls"].append(seen["calls"])
                e1 = cache_entries(mesh_device)
                nb = -1 if e0 is None or e1 is None else e1 - e0
                builds = max(builds, nb)
                m = {s: {k: P._med(res[s][k]) for k in ("sync", "end")} for s in SIDES}
                calls = {s: max(res[s]["calls"]) for s in SIDES}
                # the op's device time inside real chunks (the previous and the timed chunk of SP2M_PROF runs a side)
                in_model = {}
                for side in SIDES:
                    with _pc.switch(KEY, side):
                        profiler.enable(mesh_device, rt=True)
                        try:
                            seen["prof"], seen["calls"] = True, 0
                            for _ in range(int(os.environ.get("SP2M_PROF", "3"))):
                                P._timed(cell, False, "sync")
                            seen["prof"] = False
                            profiler.signpost("end")
                            profiler.finish_rt()
                            prof = profiler.result()
                        finally:
                            seen["prof"] = False
                            profiler.disable()
                    n = max(seen["calls"], 1)
                    in_model[side] = prof["kernel_ns"].get("sp2_sdpa", float("nan")) / n / 1e6
                if seen["cap"] is None:  # (a cell whose attention does not go through sdpa_lanes)
                    report[f"steady|{name}"] = {**res, "median": m, "mismatch": nm, "builds": nb, "in_model": in_model}
                    print(
                        f"SP2M steady|{name}: sync {m['off']['sync']:.2f} -> {m['on']['sync']:.2f}; device end stamp "
                        f"{m['off']['end']:.2f} -> {m['on']['end']:.2f}; sdpa_lanes calls off {calls['off']} on "
                        f"{calls['on']}; layers differing {nm}/{len(a)}; builds {nb}",
                        flush=True,
                    )
                    continue
                # real picks: locality under main's plan (emulated) per chip, and the op alone on the captured inputs
                att, q_rm, bufs, loc, index, window = seen["cap"]
                idx_chips = [ttnn.to_torch(t).to(torch.int64) for t in ttnn.get_device_tensors(index)]
                rows = int(bufs[0].shape[-2])
                loc_rows = []
                for c, it in enumerate(idx_chips):
                    it = torch.where(it == 0xFFFFFFFF, torch.full_like(it, -1), it)
                    staged, share, nsamp = plan_emulated(it, rows, n_cores, top_from=128)
                    valid = it[0, 0, :, 128:]
                    valid = valid[valid >= 0]
                    distinct_blocks = int(torch.unique(valid >> 10).numel()) if valid.numel() else 0
                    loc_rows.append((c, len(staged), share, int(valid.numel()), distinct_blocks))
                op_ms = {}
                profiler.enable(mesh_device, rt=True)
                try:
                    for side in SIDES:
                        with _pc.switch(KEY, side):
                            o = base(att, ttnn.clone(q_rm), bufs, loc, index, window)
                            ttnn.deallocate(o)
                            profiler.signpost(f"op|{side}")
                            for _ in range(iters):
                                ttnn.deallocate(base(att, ttnn.clone(q_rm), bufs, loc, index, window))
                    profiler.signpost("end")
                    profiler.finish_rt()
                    prof = profiler.result()
                finally:
                    profiler.disable()
                for side in SIDES:  # (the clone of q a call is in the time on both sides alike)
                    op_ms[side] = prof["kernel_ns"].get(f"op|{side}", float("nan")) / iters / 1e6
                ttnn.deallocate(q_rm)
                ttnn.deallocate(index)
                seen["cap"] = None
                shares = [r[2] for r in loc_rows]
                row = {
                    **res,
                    "median": m,
                    "mismatch": nm,
                    "layers": len(a),
                    "builds": nb,
                    "calls": calls,
                    "locality": loc_rows,
                    "history_rows": rows,
                    "op_ms": op_ms,
                    "in_model": in_model,
                }
                report[f"steady|{name}"] = row
                g_sync = round(m["off"]["sync"] - m["on"]["sync"], 3)
                g_end = round(m["off"]["end"] - m["on"]["end"], 3)
                tag = f"steady_{case}_p{h}"
                metrics.record(f"sp2m_sync_gain_ms_{tag}", g_sync)
                metrics.record(f"sp2m_end_gain_ms_{tag}", g_end)
                print(
                    f"SP2M steady|{name}: sync {m['off']['sync']:.2f} -> {m['on']['sync']:.2f} (gain {g_sync:+.2f}); "
                    f"device end stamp {m['off']['end']:.2f} -> {m['on']['end']:.2f} (gain {g_end:+.2f}); "
                    f"sdpa_lanes calls a chunk off {calls['off']} on {calls['on']}; layers differing {nm}/{len(a)}; "
                    f"builds {nb}; real picks (history rows {rows}, {rows >> 10} blocks): staged blocks per chip "
                    f"{min(r[1] for r in loc_rows)}..{max(r[1] for r in loc_rows)}, share of picks inside "
                    f"{min(shares) * 100:.1f}..{max(shares) * 100:.1f} % (median "
                    f"{sorted(shares)[len(shares) // 2] * 100:.1f} %), distinct blocks a chip "
                    f"{min(r[4] for r in loc_rows)}..{max(r[4] for r in loc_rows)}; op alone off "
                    f"{op_ms['off']:.4f} -> on {op_ms['on']:.4f} ms; in the model a call off {in_model['off']:.4f} -> "
                    f"on {in_model['on']:.4f} ms",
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
    metrics.record("sp2m_output_mismatch", mism)
    metrics.record("sp2m_program_builds", builds)
    assert mism == 0, f"SP.2: {mism} layer outputs differ off vs on"
    assert builds <= 0, f"program builds after warm-up: {builds}"

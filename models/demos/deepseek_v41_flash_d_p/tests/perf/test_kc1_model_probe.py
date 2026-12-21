# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""KC.1 probe (F340, model level): COMPRESSOR_FUSED on (the fused KV compressor op,
ttnn.operations.ds41_kv_compressor) vs off (the stock compressor), both with COMPRESS_KV_SERVED=bfp4_rows, on the
held serving model (layers 0-20 under DECODER_SKIP=decode: the KV sources 2, 8, 14 (ratio 2) and 20 (ratio 1); the
fewest layers that run the changed code at both ratios), BRINGUP_CHUNK=8192, one load, the switch flipped per call.

Cells KC1_CELLS (``<case>|<history>``): ``single|h`` (one request, a whole 8192 chunk at h), ``single5k|h`` (one
request, a 5120-token chunk at h: the last chunk of a request, rows past the end zeroed), packed ``4x2k|h``
(ladder_common.CASES, runtime.prefill_packed). Kind steady (the real previous chunk untimed, then the timed one).
Per cell and side:
- runs at all (STEP 0: KC1_SIDES=off is the stock compressor with bfp4_rows on: no op, only that it runs);
- determinism: the same chunk twice a side, every layer's output digest equal (must be 0 differing);
- on vs off: layers whose bytes differ (expected: the op rounds the DeepSeek way, FUSED_COMPRESSOR_SPEC.md) and the
  last layer output's rel L2 on vs off (a rough accuracy check; the gate judges against the goldens);
- walls: KC1_N rounds, each side once a round in a seeded random order: sync wall (entry -> sync) and the device-clock
  span (begin -> end, worst chip), median;
- builds: program-cache entries added after warm-up (must be 0);
- reach: fused op calls and records-served writes a timed chunk (tt/compressor.FUSED_STATS); RG.1: the gather
  engine's chunks (packed gather_hide.STATS engine_chunks + single_gather.STATS chunks) and the served records copied
  into record buffers (history_gather.STATS record_copies) over the determinism runs; KC1_EXPECT_ENGINE (cells, comma
  separated): cells that must run the gather engine (asserted).
Writes KC1_OUT (json, default /scratch/$USER/kc1/model_probe.json) and prints a line a cell.

    BRINGUP_CHUNK=8192 DS41_COMPRESS_KV_SERVED=bfp4_rows <the gate's packed env> \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_model_probe.py   (resident submit)
"""

from __future__ import annotations

import importlib
import json
import os
import random
import sys
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P


# (the chunk from this run's env; a resident runner's model reload may have dropped the module from sys.modules while
# its package still holds the old one: reload what is loaded, import what is not, DS41-596)
def _fresh(name: str):
    return importlib.reload(sys.modules[name]) if name in sys.modules else importlib.import_module(name)


_pc = _fresh("models.demos.deepseek_v41_flash_d_p.tests.packed.packed_common")
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("KC1_CELLS", "KC1_N", "KC1_OUT", "KC1_SEED", "KC1_SIDES", "KC1_EXPECT_ENGINE")
BATCH_LAYERS = "executed"
CELLS = ("single|131072", "single5k|131072", "4x2k|131072")
KEY = "COMPRESSOR_FUSED"
SHORT = 5120  # single5k: the request's last chunk ends 5120 tokens in


class Cell(P.Cell):
    """P.Cell plus ``single5k``: one request whose timed chunk holds SHORT tokens (actual_end = start + SHORT)."""

    def __init__(self, runtime, kv, mesh, case, h, text):
        super().__init__(runtime, kv, mesh, "single" if case.startswith("single") else case, h, text, text)
        self.short = SHORT if case == "single5k" else None

    def prepare(self, prev: bool, ws: bool, it: int | None = None):
        if not (self.single and self.short and not prev):
            return super().prepare(prev, ws, it)
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

        s, n, ids = self.h, self.short, self.single_ids
        pay = R.server_payload(ids[s : s + n].tolist(), s, s + n, chunk=P.CHUNK, sp=self.sp)
        inp = C.payload_tensor(self.mesh, pay)
        window = [int(ids[p]) for p in range(s - 3, s)]

        def call():
            self.runtime.prefill_chunk(
                inp,
                self.kv,
                slot_id=0,
                actual_start=s,
                actual_end=s + n,
                global_write_start=None,
                prev_token_ids=window,
            )

        return inp, call


def _last_out(cell, ws):
    """The timed chunk once (fixed order), every layer's digest and the last layer's output on the host."""
    import torch

    import ttnn

    model = cell.runtime.model
    last = cell.runtime.layer_ids[-1]
    keep = {}
    orig = model.layer

    def dl(i, *a, **k):
        r = orig(i, *a, **k)
        if dl.on and i == last:
            ts = r.tensors() if hasattr(r, "tensors") else []
            if ts:
                keep["t"] = torch.cat([ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(ts[0])])
        return r

    dl.on = True  # (P._timed runs the previous chunk first: the timed chunk's last layer is the one kept)
    model.layer = dl
    try:
        dig = P._timed(cell, ws, "sync", it=0, digest="all")["digests"]
    finally:
        model.layer = orig
    return dig, keep.get("t")


@pytest.mark.timeout(4 * 3600)
def test_kc1_model_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import compressor as CMP
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, single_gather
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    choices = settings.table[KEY].choices if KEY in settings.table else ("off",)
    sides = tuple(x.strip() for x in os.environ.get("KC1_SIDES", "off,on").split(",") if x.strip() in choices)
    assert sides and sides[0] == "off", sides
    L = _fresh("models.demos.deepseek_v41_flash_d_p.tests.packed.ladder_common")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert (
        settings.get("COMPRESS_KV_SERVED") == "bfp4_rows"
    ), "KC.1 compares both sides with COMPRESS_KV_SERVED=bfp4_rows"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = P._env_list("KC1_CELLS", CELLS)
    n_rounds = int(os.environ.get("KC1_N", "8"))
    rng = random.Random(int(os.environ.get("KC1_SEED", "1")))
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
    saved_state = model.state
    hmax = max(int(c.split("|")[1]) for c in cells)
    text = PositionGolden(S, (nmax - 1) * P.SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    stamps = gather_hide.stamps(mesh_device)
    assert stamps is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, stamps)
    sr = P.StampRec(stamps)
    o_embed = model.embed

    def embed(*a, **k):
        sr("embed")
        return o_embed(*a, **k)

    had_embed = "embed" in model.__dict__
    model.embed = embed
    out = os.environ.get("KC1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/kc1/model_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz, "sides": sides}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    nondet, builds, unreached = 0, 0, 0
    expect_engine = set(P._env_list("KC1_EXPECT_ENGINE", ()))
    no_engine = []

    def eng_count():  # RG.1: gather-engine chunks (packed + single) and served-record copies so far
        return (
            gather_hide.STATS.get("engine_chunks", 0) + single_gather.STATS["chunks"],
            history_gather.STATS.get("record_copies", 0),
        )

    t_all = time.time()
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            cell = Cell(runtime, kv, mesh_device, case, h, text)
            ctx = ExitStack()
            ctx.enter_context(packed("off" if cell.single else "on"))
            if not cell.single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                ws = False
                res = {s: {"sync": [], "end": []} for s in sides}
                for side in sides:
                    with _pc.switch(KEY, side):
                        warm_up(mesh_device, lambda: round(P._timed(cell, ws, "sync")["wall"], 1))
                        P._timed(cell, ws, "sync", st=sr)
                dig, last, reach = {}, {}, {}
                g0 = eng_count()
                w0 = dict(getattr(CMP, "STATS", {}))  # PW.1: served-record encodes / moves over the determinism runs
                for side in sides:
                    with _pc.switch(KEY, side):
                        a0 = dict(CMP.FUSED_STATS) if hasattr(CMP, "FUSED_STATS") else {}
                        d1, t1 = _last_out(cell, ws)
                        a1 = dict(CMP.FUSED_STATS) if hasattr(CMP, "FUSED_STATS") else {}
                        d2, _ = _last_out(cell, ws)
                        reach[side] = {k: a1.get(k, 0) - a0.get(k, 0) for k in a1}
                        nd = sum(1 for x, y in zip(d1, d2) if x != y) + abs(len(d1) - len(d2))
                        nondet += nd
                        dig[side], last[side] = d1, t1
                        report.setdefault(name, {})[f"nondet_{side}"] = nd
                g1 = eng_count()
                report.setdefault(name, {}).update(engine_chunks=g1[0] - g0[0], record_copies=g1[1] - g0[1])
                pw1 = {k: v - w0.get(k, 0) for k, v in getattr(CMP, "STATS", {}).items()}
                report[name]["pw1"] = pw1
                if CMP.compress_kv_served_bfp4() and not pw1.get("row_moves"):
                    no_engine.append(f"{name} (PW.1: no served-record moves under bfp4_rows)")
                if name in expect_engine and g1[0] == g0[0]:
                    no_engine.append(name)
                if name in expect_engine and CMP.compress_kv_served_bfp4() and g1[1] == g0[1]:
                    no_engine.append(f"{name} (no served-record copies under bfp4_rows)")  # OV-162: no bf16 pack
                if "on" in sides and not reach["on"].get("calls"):
                    unreached += 1
                e0 = cache_entries(mesh_device)
                for _ in range(n_rounds):
                    for side in rng.sample(list(sides), len(sides)):
                        with _pc.switch(KEY, side):
                            r = P._timed(cell, ws, "sync", st=sr)
                            sp = sr.spans(ghz)
                        res[side]["sync"].append(round(r["wall"], 3))
                        res[side]["end"].append(sp.get("end", 0.0))
                e1 = cache_entries(mesh_device)
                nb = -1 if e0 is None or e1 is None else e1 - e0
                builds = max(builds, nb)
                m = {s: {k: P._med(res[s][k]) for k in ("sync", "end")} for s in sides}
                row = {**res, "median": m, "builds": nb, "reach": reach, "layers": len(dig["off"])}
                line = f"KC1 {name}: off sync {m['off']['sync']:.2f} end {m['off']['end']:.2f}"
                if "on" in sides:
                    diff = sum(1 for x, y in zip(dig["off"], dig["on"]) if x != y)
                    a, b = last["off"], last["on"]
                    rel = float((a - b).norm() / a.norm()) if a is not None and b is not None else -1.0
                    row.update(layers_differing=diff, last_rel=rel)
                    tag = f"{case}_p{h}"
                    metrics.record(f"kc1m_sync_ms_off_{tag}", m["off"]["sync"])
                    metrics.record(f"kc1m_sync_ms_on_{tag}", m["on"]["sync"])
                    metrics.record(f"kc1m_end_ms_off_{tag}", m["off"]["end"])
                    metrics.record(f"kc1m_end_ms_on_{tag}", m["on"]["end"])
                    line += (
                        f"; on sync {m['on']['sync']:.2f} end {m['on']['end']:.2f} (gain sync "
                        f"{m['off']['sync'] - m['on']['sync']:+.3f}, end {m['off']['end'] - m['on']['end']:+.3f}); "
                        f"layers differing on vs off {diff}/{len(dig['off'])}, last layer rel {rel:.3e}; "
                        f"reach on {reach['on']}"
                    )
                line += f"; nondeterministic layers {report[name].get('nondet_off')}; builds {nb}"
                line += f"; PW.1 record encodes / moves {report[name].get('pw1')}"
                report[name].update(row)
                print(line, flush=True)
                dump()
    finally:
        if had_embed:
            model.embed = o_embed
        else:
            model.__dict__.pop("embed", None)
        model.state = saved_state
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"KC1 probe -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("kc1m_nondeterministic_layers", nondet)
    metrics.record("kc1m_program_builds", builds)
    assert nondet == 0, f"KC.1: {nondet} layer outputs differ between two runs of the same chunk and side"
    assert builds <= 0, f"program builds after warm-up: {builds}"
    assert unreached == 0, f"KC.1: {unreached} cells never called the fused op on the on side"
    assert not no_engine, f"RG.1: cells that never ran the gather engine: {no_engine}"

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.3 diagnosis: one chunk's host timeline, IDS_READ_ASYNC off vs on, on the held model (the HS.3 probe's cells and
serving entries; tests/perf/test_hs3_ids_chain_probe.py). Per timed chunk (sync kind: previous chunk, sync, timed
chunk), host ms from the entry's call: the entry's begin returned (model.begin_chunk / begin_packed), the embedding's
call, every layer's call and return, the first engram layer's rows taken (take_engram_rows: its wait), the engram
worker's first job (start / end) and, on, the C++ chain (its start, the read's completion, its end; steady_clock ==
perf_counter's CLOCK_MONOTONIC). Medians over HS3T_N rounds a side (seeded random order), printed a line a cell.

    <the gate's walls env> HS3T_CELLS=single|131072,4x2k|131072 HS3T_N=5 scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs3_timeline.py
"""

from __future__ import annotations

import os
import random
import statistics
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("HS3T_CELLS", "HS3T_N", "HS3T_SIDES")
BATCH_LAYERS = "executed"
CHUNK = _pc.CHUNK


@pytest.mark.timeout(3600)
def test_hs3_timeline(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.common.bringup.testing.profile import PositionGolden
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import model as M
    from models.demos.deepseek_v41_flash_d_p.tt.engram import TtEngramRows

    cells = [c for c in os.environ.get("HS3T_CELLS", "single|131072,4x2k|131072").split(",") if c]
    sides = [s for s in os.environ.get("HS3T_SIDES", "off,on").split(",") if s]
    n = int(os.environ.get("HS3T_N", "5"))
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max([len(L.CASES[c.split("|")[0]]) for c in cells if not c.startswith("single")] + [1])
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
    ev = []  # (name, perf_counter)
    rec = {"on": False}

    def mark(name, t=None):
        if rec["on"]:
            ev.append((name, time.perf_counter() if t is None else t))

    def wrap_obj(obj, attr, name):
        orig = getattr(obj, attr)

        def w(*a, **k):
            mark(name + ">")
            try:
                return orig(*a, **k)
            finally:
                mark(name + "<")

        setattr(obj, attr, w)
        return orig

    def wrap_cls(cls, attr, name, static=False):
        orig = cls.__dict__[attr]
        fn = orig.__func__ if isinstance(orig, staticmethod) else orig

        def w(*a, **k):
            mark(name + ">")
            try:
                return fn(*a, **k)
            finally:
                mark(name + "<")

        setattr(cls, attr, staticmethod(w) if isinstance(orig, staticmethod) else w)
        return orig

    restore_cls = [
        (M.TtDS41Model, "_chain_job", wrap_cls(M.TtDS41Model, "_chain_job", "job")),
        (TtEngramRows, "fill_tp", wrap_cls(TtEngramRows, "fill_tp", "job")),
        (TtEngramRows, "fill_tp_glued", wrap_cls(TtEngramRows, "fill_tp_glued", "job")),
    ]
    o_layer = model.layer
    first_eng = min(model.engram)

    def layer(i, *a, **k):
        mark(f"L{i}>")
        try:
            return o_layer(i, *a, **k)
        finally:
            mark(f"L{i}<")

    model.layer = layer
    o_take = wrap_obj(model, "take_engram_rows", "take")
    o_embed = wrap_obj(model, "embed", "embed")
    o_bc = wrap_obj(model, "begin_chunk", "begin")
    o_bp = wrap_obj(model, "begin_packed", "begin")
    rng = random.Random(1)
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            cell = P.Cell(runtime, kv, mesh_device, case, h, text, text)
            ctx = ExitStack()
            ctx.enter_context(_pc.packed("off" if cell.single else "on"))
            if not cell.single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for side in sides:
                    with _pc.switch(P.KEY, side):
                        warm_up(mesh_device, lambda: round(P._timed(cell, False, "sync")["wall"], 1))
                rows = {s: [] for s in sides}
                for _ in range(n):
                    for side in rng.sample(sides, len(sides)):
                        with _pc.switch(P.KEY, side):
                            p_inp, p_call = cell.prepare(True, False)
                            t_inp, t_call = cell.prepare(False, False)
                            p_call()
                            model.sync()
                            ev.clear()
                            rec["on"] = True
                            t0 = time.perf_counter()
                            t_call()
                            mark("entry<")
                            model.sync()
                            mark("sync<")
                            rec["on"] = False
                            ids = model.engram_times.get("ids") if side != "off" else None
                            if ids and "chain_t" in ids:
                                for nm, us in zip(("chain>", "landed", "chain<"), ids["chain_t"]):
                                    ev.append((nm, us / 1e6))
                            e1 = model.engram_times.get(first_eng) or {}
                            row = {}
                            for nm, t in ev:
                                # (first occurrence: the first engram layer's job / take; begin<: the outer begin's)
                                if nm not in row or nm == "begin<":
                                    row[nm] = round((t - t0) * 1e3, 3)
                            row["l1_wait"] = round(e1.get("wait", 0.0), 3)
                            for k in ("hash", "lookup_pack", "upload", "ids_prep"):
                                if k in e1:
                                    row["e_" + k] = round(e1[k], 3)
                            rows[side].append(row)
                            import ttnn

                            ttnn.deallocate(p_inp)
                            ttnn.deallocate(t_inp)
                for side in sides:
                    keys = sorted(
                        {k for r in rows[side] for k in r},
                        key=lambda k: statistics.median([r[k] for r in rows[side] if k in r]),
                    )
                    med = {k: round(statistics.median([r[k] for r in rows[side] if k in r]), 3) for k in keys}
                    print(f"HS3T {name} {side}: " + " ".join(f"{k}={v}" for k, v in med.items()), flush=True)
    finally:
        rec["on"] = False
        model.layer = o_layer
        for attr in ("take_engram_rows", "embed", "begin_chunk", "begin_packed"):
            model.__dict__.pop(attr, None)
        for cls, attr, orig in restore_cls:
            setattr(cls, attr, orig)
        model.state = saved_state
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)

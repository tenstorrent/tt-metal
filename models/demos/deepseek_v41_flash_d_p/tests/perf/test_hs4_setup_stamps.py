# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.4 (OWNER 2026-12-05): where the host goes between a serving chunk's entry and layer 0's first launch, piece by
piece, on the held model (layers 0-20 under DECODER_SKIP=decode, the gate's walls env; one load). The HS.3 probe's cells
(tests/perf/test_hs3_ids_chain_probe.Cell: packed through runtime.prefill_packed, ``single`` through
runtime.prefill_chunk with prev_token_ids). Per timed chunk (sync kind: previous chunk, sync, timed chunk) every wrapped
function's inclusive host ms before layer 0's call (summed over its calls), its call count, the offsets of the embed
and layer 0 calls from the entry, and device-clock stamps (gather_hide.Stamps: begin before the entry, at the embed,
at layer 0's call): device ms begin -> embed / L0, worst chip. Medians over HS4S_N rounds a side (HS4S_SIDES: values
of HOST_SETUP_CPP; seeded random order). Prints one block a cell / kind / side, writes HS4S_OUT (json).

    <the gate's walls env> HS4S_CELLS=4x2k|131072,single|131072 HS4S_N=5 scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs4_setup_stamps.py
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("HS4S_CELLS", "HS4S_N", "HS4S_SIDES", "HS4S_KINDS", "HS4S_OUT")
BATCH_LAYERS = "executed"
CHUNK = _pc.CHUNK
KEY = "HOST_SETUP_CPP"


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


class Rec:
    """Inclusive host ms of wrapped functions before layer 0's call."""

    def __init__(self):
        self.on = False
        self.t0 = 0.0
        self.tot, self.cnt, self.first = {}, {}, {}
        self.stop = False

    def reset(self):
        self.tot, self.cnt, self.first = {}, {}, {}
        self.stop = False

    def mark(self, name):
        if self.on and not self.stop and name not in self.first:
            self.first[name] = (time.perf_counter() - self.t0) * 1e3

    def add(self, name, dt):
        if self.on and not self.stop:
            self.tot[name] = self.tot.get(name, 0.0) + dt
            self.cnt[name] = self.cnt.get(name, 0) + 1


def _wrap(rec, restore, target, attr, label):
    raw = target.__dict__.get(attr) if isinstance(target, type) else getattr(target, attr, None)
    if raw is None:
        return
    is_static = isinstance(raw, staticmethod)
    fn = raw.__func__ if is_static else raw

    def w(*a, **k):
        if not rec.on or rec.stop:
            return fn(*a, **k)
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            rec.add(label, (time.perf_counter() - t) * 1e3)

    setattr(target, attr, staticmethod(w) if is_static else w)
    restore.append((target, attr, raw))


@pytest.mark.timeout(3 * 3600)
def test_hs4_setup_stamps(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_hs3_ids_chain_probe as P
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, glued_derive, history_gather, ids_read, index_keys
    from models.demos.deepseek_v41_flash_d_p.tt import model as M
    from models.demos.deepseek_v41_flash_d_p.tt import owned_keys, packed_device, packed_glued, single_gather
    from models.demos.deepseek_v41_flash_d_p.tt.engram import TtEngramRows
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode"
    cells = _env_list("HS4S_CELLS", ("4x2k|131072", "8x1k|131072", "single|131072"))
    kinds = _env_list("HS4S_KINDS", ("steady", "resumed"))
    sides = _env_list("HS4S_SIDES", ("cur",))
    n = int(os.environ.get("HS4S_N", "5"))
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
    stamps = gather_hide.stamps(mesh_device)
    assert stamps is not None
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, stamps)

    rec = Rec()
    srows = []
    restore = []
    acls = type(adapter)
    for attr in (
        "_run",
        "state",
        "_ids_async",
        "_pending_ids",
        "_host_ids",
        "_host_ids_packed",
    ):
        _wrap(rec, restore, acls, attr, "adapter." + attr)
    for attr in (
        "begin_chunk",
        "begin_packed",
        "wait_engram",
        "end_packed",
        "_chain_plan",
        "_window_policy",
        "_begin_engram_chain",
        "_begin_engram_glued",
        "reorder_ids",
        "hold_history",
        "build_tail",
    ):
        _wrap(rec, restore, M.TtDS41Model, attr, "model." + attr)
    for attr in ("note_tokens", "note_tail", "take_engram_tail", "ensure_history"):
        _wrap(rec, restore, M.DS41DeviceState, attr, "state." + attr)
    for attr in ("__init__", "start"):
        _wrap(rec, restore, ids_read.PendingIds, attr, "PendingIds." + attr)
    for attr in ("__init__", "bind", "enter", "leave"):
        _wrap(rec, restore, packed_device.PackedChunk, attr, "PackedChunk." + attr)
    for attr in ("as_run_desc", "pending_ids_from_input", "glued_dev_ids", "_nat_from_rows"):
        _wrap(rec, restore, packed_device, attr, "packed_device." + attr)
    _wrap(rec, restore, packed_glued, "glued_call_ok", "glued_call_ok")
    _wrap(rec, restore, packed_glued.GluedCall, "__init__", "GluedCall.__init__")
    _wrap(rec, restore, packed_glued.GluedGeo, "__init__", "GluedGeo.__init__")
    _wrap(rec, restore, glued_derive, "derive", "glued_derive.derive")
    dcls = None
    for nm in dir(glued_derive):
        o = getattr(glued_derive, nm)
        if isinstance(o, type) and "begin" in o.__dict__ and "moe_span" in o.__dict__:
            dcls = o
    if dcls is not None:
        _wrap(rec, restore, dcls, "begin", "derive.begin")
        _wrap(rec, restore, dcls, "moe_span", "derive.moe_span")
    _wrap(rec, restore, history_gather, "owned_begin", "history_gather.owned_begin")
    _wrap(rec, restore, history_gather, "new_chunk", "history_gather.new_chunk")
    _wrap(rec, restore, owned_keys.Keys, "__init__", "owned_keys.Keys")
    _wrap(rec, restore, gather_hide.Hide, "__init__", "gather_hide.Hide")
    _wrap(rec, restore, single_gather, "finish", "single_gather.finish")
    _wrap(rec, restore, index_keys, "new_chunk", "index_keys.new_chunk")
    for attr in ("allocate_tp", "upload_pieces", "chain_stage", "allocate", "new_tail", "next_tail"):
        _wrap(rec, restore, TtEngramRows, attr, "engram." + attr)

    o_layer = model.layer
    o_embed = model.embed

    def embed(*a, **k):
        rec.mark("embed")
        if rec.on and not rec.stop:
            srows.append(("embed", stamps("compute")))
        t = time.perf_counter()
        try:
            return o_embed(*a, **k)
        finally:
            rec.add("model.embed", (time.perf_counter() - t) * 1e3)

    def layer(i, *a, **k):
        if rec.on and not rec.stop and i == layers[0]:
            rec.mark("L0")
            srows.append(("L0", stamps("compute")))
            rec.stop = True
        return o_layer(i, *a, **k)

    model.embed = embed
    model.layer = layer
    out = os.environ.get("HS4S_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/hs4/stamps.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "rounds": n, "ghz": ghz, "sides": sides}}
    rng = random.Random(1)

    def side_ctx(side):
        return _pc.switch(KEY, side) if side != "cur" else ExitStack()

    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            cell = P.Cell(runtime, kv, mesh_device, case, h, text, text)
            ctx = ExitStack()
            ctx.enter_context(_pc.packed("off" if cell.single else "on"))
            if not cell.single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for kind in kinds:
                    ws = kind == "resumed"
                    for side in sides:
                        with side_ctx(side):
                            warm_up(mesh_device, lambda: round(P._timed(cell, ws, "sync")["wall"], 1))
                    rows = {s: [] for s in sides}
                    for _ in range(n):
                        for side in rng.sample(sides, len(sides)):
                            with side_ctx(side):
                                p_inp, p_call = cell.prepare(True, ws)
                                t_inp, t_call = cell.prepare(False, ws)
                                p_call()
                                model.sync()
                                rec.reset()
                                srows.clear()
                                srows.append(("begin", stamps("compute")))
                                rec.on = True
                                rec.t0 = time.perf_counter()
                                t_call()
                                t_ret = (time.perf_counter() - rec.t0) * 1e3
                                rec.on = False
                                srows.append(("end", stamps("compute")))
                                model.sync()
                                wall = (time.perf_counter() - rec.t0) * 1e3
                                cell.it += 1
                                clocks = stamps.read()
                                sl = {nm: s for nm, s in srows}
                                dev = {}
                                for nm in ("embed", "L0", "end"):
                                    if nm in sl:
                                        dev["dev_" + nm] = max(
                                            (int(c[sl[nm]]) - int(c[sl["begin"]])) / ghz / 1e6 for c in clocks
                                        )
                                row = {"wall": wall, "entry_ret": t_ret, **dev}
                                for k, v in rec.first.items():
                                    row["t_" + k] = v
                                for k, v in rec.tot.items():
                                    row[k] = v
                                    row["#" + k] = rec.cnt[k]
                                rows[side].append(row)
                                import ttnn

                                ttnn.deallocate(p_inp)
                                ttnn.deallocate(t_inp)
                    for side in sides:
                        keys = sorted({k for r in rows[side] for k in r if not k.startswith("#")})
                        med = {k: round(statistics.median([r[k] for r in rows[side] if k in r]), 4) for k in keys}
                        cnt = {
                            k[1:]: max(r.get(k, 0) for r in rows[side])
                            for r in rows[side]
                            for k in r
                            if k.startswith("#")
                        }
                        report[f"{kind}|{name}|{side}"] = {"median": med, "count": cnt, "rows": rows[side]}
                        print(
                            f"HS4S {kind}|{name}|{side}: wall {med.get('wall')} entry_ret {med.get('entry_ret')} "
                            f"t_embed {med.get('t_embed')} t_L0 {med.get('t_L0')} dev_embed {med.get('dev_embed')} "
                            f"dev_L0 {med.get('dev_L0')} dev_end {med.get('dev_end')}",
                            flush=True,
                        )
                        order = sorted(
                            (k for k in med if k not in ("wall", "entry_ret") and not k.startswith(("t_", "dev_"))),
                            key=lambda k: -med[k],
                        )
                        for k in order:
                            print(f"HS4S     {k:40s} {med[k]:8.3f} ms  x{cnt.get(k, 0)}", flush=True)
                    with open(out, "w") as f:
                        json.dump(report, f, default=str)
    finally:
        rec.on = False
        model.__dict__.pop("layer", None)
        model.__dict__.pop("embed", None)
        for target, attr, raw in reversed(restore):
            setattr(target, attr, raw)
        model.state = saved_state
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
    print(f"HS4S -> {out}", flush=True)

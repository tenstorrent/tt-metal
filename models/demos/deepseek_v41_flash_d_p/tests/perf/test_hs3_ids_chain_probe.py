# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.3 (OWNER 2026-12-05): the chunk's ids readback off the main thread with the engram worker's whole chain in one
GIL-free C++ job (IDS_READ_ASYNC on vs off, call-time; tt/ids_read.PendingIds, tt/csrc/engram_host.cpp chain_start),
on the held full model (layers 0-20 under DECODER_SKIP=decode; BRINGUP_CHUNK=8192 and the gate's walls env), one load.
(HS.2's probe, tests/perf/test_hs2_ids_async_probe.py, with HS3_ names and the chain's own times.)

Every chunk goes through a serving entry: packed cells (``<case>|<history>``, case a ladder_common.CASES key) through
runtime.prefill_packed (the ladder's descriptor: ChunkDescriptor.packed for 4x2k, GluedChunk else; segment k in slot
k reading the text from k x 4096, the order rotating every chunk), ``single|<history>`` through runtime.prefill_chunk
with prev_token_ids (tt-d-gen's prefill_token_window). Kinds HS3_KINDS: steady, resumed (write_start = start + 128).
Per cell and kind, both sides warmed first, then:
- bytes (the quick accuracy check): the same chunk (fixed order, its previous chunk re-run first, same side) once a
  side with every layer's output read back (sha1): layers whose bytes differ (hs3_output_mismatch, summed);
- walls: HS3_N rounds, each side once a round in a seeded random order (DS41-500):
  ``sync``: the real previous chunk untimed, a sync, then the timed chunk's wall (entry -> sync; the ladder's clock),
  with device-clock stamps (gather_hide.Stamps, compute core (0, 0), every chip) at the clock's start (``begin``,
  before the entry), at the embedding's entry (layer 0 starts) and after the entry returns (``end``): device ms from
  begin to layer 0 and to the chunk's end, worst chip;
  ``b2b``: the previous chunk and the timed one back to back with no sync between (as the engine runs them): the
  pair's wall (prev entry -> sync);
- builds: program-cache entries added after warm-up (must be 0).
Stress (HS3_STRESS chunks a cell, on side, back to back, no sync; every layer's output digest of every timed
chunk against the off side's): thread safety of the chain's wait while the main thread enqueues.
Writes HS3_OUT (json, default /scratch/$USER/hs3/probe.json) and prints a line a cell.

    <the gate's walls env> HS3_N=10 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs3_ids_chain_probe.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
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
BATCH_ITEM_VARS = ("HS3_CELLS", "HS3_N", "HS3_OUT", "HS3_KINDS", "HS3_SEED", "HS3_STRESS", "HS3_SIDES")
BATCH_LAYERS = "executed"
CELLS = tuple(f"{c}|{h}" for h in (131072, 1024000) for c in ("4x2k", "8x1k", "4x1792s", "single"))
SIDES = tuple(x.strip() for x in os.environ.get("HS3_SIDES", "off,on").split(",") if x.strip())  # off first
SHIFT = 4096
REPLAY = 128
KEY = "IDS_READ_ASYNC"


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _med(xs):
    return round(statistics.median(xs), 3) if xs else 0.0


def _sha(h) -> str | None:
    import torch

    import ttnn

    ts = h.tensors() if hasattr(h, "tensors") else ([h] if hasattr(h, "is_allocated") else [])
    if not ts:
        return None
    hsh = hashlib.sha1()
    for t in ts:
        for d in ttnn.get_device_tensors(t):
            hsh.update(ttnn.to_torch(d).contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes())
    return hsh.hexdigest()


class Cell:
    """One cell through its serving entry."""

    def __init__(self, runtime, kv, mesh, case, h, text, single_ids):
        from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
        from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk

        self.runtime, self.kv, self.mesh, self.case, self.h, self.text = runtime, kv, mesh, case, h, text
        self.single = case == "single"
        self.single_ids = single_ids
        self.lens = (CHUNK,) if self.single else L.CASES[case]
        self.make = (
            (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
            if case == "4x2k"
            else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
        )
        self.sp = int(tuple(mesh.shape)[0])
        self.it = 0

    def prepare(self, prev: bool, ws: bool, it: int | None = None):
        """The engine's H2D payload and the entry's call (before the clock)."""
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
        from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

        rt = self.runtime
        if self.single:
            s = self.h - CHUNK if prev else self.h
            w = s + REPLAY if (ws and not prev) else None
            ids = self.single_ids
            pay = R.server_payload(ids[s : s + CHUNK].tolist(), s, s + CHUNK, chunk=CHUNK, sp=self.sp)
            inp = C.payload_tensor(self.mesh, pay)
            window = [int(ids[p]) if p >= 0 else 0xFFFFFFFF for p in range(s - 3, s)]

            def call():
                rt.prefill_chunk(
                    inp,
                    self.kv,
                    slot_id=0,
                    actual_start=s,
                    actual_end=s + CHUNK,
                    global_write_start=w,
                    prev_token_ids=window,
                )

            return inp, call
        n = len(self.lens)
        rot = self.it if it is None else it
        order = [(k + rot) % n for k in range(n)]
        segs, lane_ids = [], []
        for k in order:
            s = self.h - (self.lens[k] if prev else 0)
            w = s + REPLAY if (ws and not prev) else None
            segs.append(Segment(k, s, s + self.lens[k], w))
            lane_ids.append(self.text[k * SHIFT + s : k * SHIFT + s + self.lens[k]].long())
        desc = self.make(segs)
        inp = rt.make_packed_input(desc, lane_ids)

        def call():
            rt.prefill_packed(inp, self.kv, desc, acks=False)

        return inp, call


def _timed(cell, ws, kind, st=None, it=None, digest=None) -> dict:
    """``sync``: prev, sync, timed (stamps when ``st``); ``b2b``: prev and timed with no sync between. ``digest``:
    'all' (every layer of the timed chunk) / 'last' (its last layer) -> out['digests']."""
    import ttnn

    model = cell.runtime.model
    out = {}
    p_inp, p_call = cell.prepare(True, ws, it)
    t_inp, t_call = cell.prepare(False, ws, it)
    digests = []
    orig = None
    if digest is not None:
        orig = model.layer
        last = cell.runtime.layer_ids[-1]

        def dl(i, *a, **k):
            r = orig(i, *a, **k)
            if dl.on and (digest == "all" or i == last):
                digests.append((i, _sha(r)))
            return r

        dl.on = False
        model.layer = dl
    try:
        model.sync()
        if kind == "sync":
            p_call()
            model.sync()
            if st is not None:
                st.rows, st.on = [], True
                st("begin")
            if digest is not None:
                model.layer.on = True
            t0 = time.perf_counter()
            MARK["embed"] = None
            t_call()
            out["host"] = (time.perf_counter() - t0) * 1e3
            if MARK["embed"] is not None:
                out["t_embed"] = (MARK["embed"] - t0) * 1e3
            e = model.engram_times.get(min(model.engram)) if model.engram else None
            if e:
                out["l1_wait"] = e.get("wait")
            if st is not None:
                st("end")
                st.on = False
            model.sync()
            out["wall"] = (time.perf_counter() - t0) * 1e3
        else:
            t0 = time.perf_counter()
            p_call()
            t1 = time.perf_counter()
            if digest is not None:
                model.layer.on = True
            t_call()
            out["host"] = (time.perf_counter() - t1) * 1e3
            model.sync()
            out["wall"] = (time.perf_counter() - t0) * 1e3
        ids_t = model.engram_times.get("ids")
        if ids_t:  # (the chain: its wait for the read, its prep, and the first layer's hash + gather in it)
            out["ids_wait"] = ids_t.get("ids_wait")
            out["chain"] = (
                (ids_t.get("ids_prep") or 0.0) + (ids_t.get("hash") or 0.0) + (ids_t.get("lookup_pack") or 0.0)
            )
    finally:
        if orig is not None:
            model.layer = orig
        ttnn.deallocate(p_inp)
        ttnn.deallocate(t_inp)
    out["digests"] = digests
    if it is None:
        cell.it += 1
    return out


MARK = {"embed": None}  # host time of the timed chunk's embed entry


class StampRec:
    """Named device-clock stamps of one chunk (names -> slot)."""

    def __init__(self, stamps):
        self.st, self.rows, self.on = stamps, [], False

    def __call__(self, name: str) -> None:
        if self.on:
            self.rows.append((name, self.st("compute")))

    def spans(self, ghz: float) -> dict:
        clocks = self.st.read()
        names = [r[0] for r in self.rows]
        if "begin" not in names or "embed" not in names or "end" not in names:
            return {}
        sl = {n: s for n, s in self.rows}
        f = lambda a, b: max((int(c[sl[b]]) - int(c[sl[a]])) / ghz / 1e6 for c in clocks)  # noqa: E731
        return {"l0_start": round(f("begin", "embed"), 4), "end": round(f("begin", "end"), 4)}


@pytest.mark.timeout(4 * 3600)
def test_hs3_ids_chain_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    global SIDES
    SIDES = tuple(x.strip() for x in os.environ.get("HS3_SIDES", "off,on").split(",") if x.strip())
    assert SIDES[0] == "off", SIDES
    importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "HS.3 measures DECODER_SKIP=decode"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = _env_list("HS3_CELLS", CELLS)
    kinds = _env_list("HS3_KINDS", ("steady", "resumed"))
    n_rounds = int(os.environ.get("HS3_N", "10"))
    n_stress = int(os.environ.get("HS3_STRESS", "6"))
    rng = random.Random(int(os.environ.get("HS3_SEED", "1")))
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
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    stamps = gather_hide.stamps(mesh_device)
    assert stamps is not None, "no gather sub-device: the stamps need gather_hide.Split"
    gather_hide.warm_stamps(mesh_device)
    ghz = W._ghz(mesh_device, stamps)
    sr = StampRec(stamps)
    o_embed = model.embed

    def embed(*a, **k):
        MARK["embed"] = time.perf_counter()
        sr("embed")
        return o_embed(*a, **k)

    had_embed = "embed" in model.__dict__
    model.embed = embed
    out = os.environ.get("HS3_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/hs3/probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "rounds": n_rounds, "ghz": ghz, "sides": SIDES}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    mism, builds, stress_bad = 0, 0, 0
    t_all = time.time()
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            cell = Cell(runtime, kv, mesh_device, case, h, text, text)
            ctx = ExitStack()
            ctx.enter_context(packed("off" if cell.single else "on"))
            if not cell.single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for kind in kinds:
                    ws = kind == "resumed"
                    key = f"{kind}|{name}"
                    fields = ("sync", "host", "b2b", "l0", "end", "ids_wait", "chain", "t_embed", "l1_wait")
                    res = {s: {f: [] for f in fields} for s in SIDES}
                    for side in SIDES:
                        with _pc.switch(KEY, side):
                            res[side]["warm"] = warm_up(
                                mesh_device, lambda: round(_timed(cell, ws, "sync")["wall"], 1)
                            ).get("warm")
                            _timed(cell, ws, "sync", st=sr)  # (the stamps' wrappers once)
                    # bytes: the same chunk (fixed order) once a side, every layer's output
                    dig = {}
                    for side in SIDES:
                        with _pc.switch(KEY, side):
                            dig[side] = _timed(cell, ws, "sync", it=0, digest="all")["digests"]
                    a = dig["off"]
                    nm = 0
                    for side in SIDES[1:]:
                        b = dig[side]
                        nm += sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                    mism += nm
                    e0 = cache_entries(mesh_device)
                    seq = []
                    for _ in range(n_rounds):
                        for side in rng.sample(SIDES, len(SIDES)):
                            with _pc.switch(KEY, side):
                                r = _timed(cell, ws, "sync", st=sr)
                                sp = sr.spans(ghz)
                                r2 = _timed(cell, ws, "b2b")
                            q = res[side]
                            q["sync"].append(round(r["wall"], 3))
                            q["host"].append(round(r["host"], 3))
                            q["l0"].append(sp.get("l0_start", 0.0))
                            q["end"].append(sp.get("end", 0.0))
                            q["b2b"].append(round(r2["wall"], 3))
                            q["t_embed"].append(round(r.get("t_embed") or 0.0, 3))
                            q["l1_wait"].append(round(r.get("l1_wait") or 0.0, 3))
                            if r.get("ids_wait") is not None and side != "off":
                                q["ids_wait"].append(round(r["ids_wait"], 3))
                                q["chain"].append(round(r["chain"], 3))
                            seq.append((side, round(r["wall"], 3), round(r2["wall"], 3), sp))
                    e1 = cache_entries(mesh_device)
                    nb = -1 if e0 is None or e1 is None else e1 - e0
                    builds = max(builds, nb)
                    # stress (every non-off side): back-to-back chunks, every layer's digest against the off side's
                    bad = 0
                    for side in SIDES[1:]:
                        with _pc.switch(KEY, side):
                            for _ in range(n_stress):
                                d = _timed(cell, ws, "b2b", it=0, digest="all")["digests"]
                                bad += int(d != dig["off"])
                    stress_bad += bad
                    keys = ("sync", "b2b", "l0", "end", "host", "t_embed", "l1_wait")
                    m = {s: {k: _med(res[s][k]) for k in keys} for s in SIDES}
                    row = {**res, "median": m, "mismatch": nm, "layers": len(a), "builds": nb, "stress_bad": bad}
                    row["seq"] = seq
                    line = [f"HS3 {key}:"]
                    for side in SIDES[1:]:
                        gain = {k: round(m["off"][k] - m[side][k], 3) for k in keys}
                        diffs = [y - x for x, y in zip(res["off"]["sync"], res[side]["sync"])]
                        row[f"gain_{side}"] = gain
                        row[f"slower_{side}"] = sum(d > 0 for d in diffs)
                        tag = f"{side}_{kind}_{case}_p{h}"
                        metrics.record(f"hs3_sync_gain_ms_{tag}", gain["sync"])
                        metrics.record(f"hs3_b2b_gain_ms_{tag}", gain["b2b"])
                        line.append(
                            f"[{side} vs off] sync {m['off']['sync']:.2f} -> {m[side]['sync']:.2f} (gain "
                            f"{gain['sync']:+.2f}, slower {row[f'slower_{side}']}/{len(diffs)}); b2b {m['off']['b2b']:.2f} "
                            f"-> {m[side]['b2b']:.2f} ({gain['b2b']:+.2f}); stamps L0 {m['off']['l0']:.3f} -> "
                            f"{m[side]['l0']:.3f}, end {m['off']['end']:.2f} -> {m[side]['end']:.2f}; host enqueue "
                            f"{m['off']['host']:.2f} -> {m[side]['host']:.2f}; host to embed {m['off']['t_embed']:.2f} -> "
                            f"{m[side]['t_embed']:.2f}; first engram wait {m['off']['l1_wait']:.2f} -> "
                            f"{m[side]['l1_wait']:.2f}; chain: read wait {_med(res[side]['ids_wait'])}, work {_med(res[side]['chain'])};"
                        )
                    report[key] = row
                    line.append(f"layers differing {nm}/{len(a)}; stress bad {bad}; builds {nb}")
                    print(" ".join(line), flush=True)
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
    print(f"HS3 probe -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("hs3_output_mismatch", mism)
    metrics.record("hs3_program_builds", builds)
    metrics.record("hs3_stress_bad", stress_bad)
    assert mism == 0, f"HS.3: {mism} layer outputs differ off vs on"
    assert stress_bad == 0, f"HS.3: {stress_bad} stress chunks differ from the off side"
    assert builds <= 0, f"program builds after warm-up: {builds}"

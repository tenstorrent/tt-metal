# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""EA.1 (OWNER 2026-12-04): the gather engine at every history (GATHER_ENGINE_ALWAYS=on) vs the history thresholds
(off: GH.1's plan below GATHER_ENGINE_MIN_HIST on the packed path, the serial prefetch below
SINGLE_GATHER_ENGINE_MIN_HIST on the single path), on the held model, one load.

BATCH_SHARED (layers 0-20 under DECODER_SKIP=decode; BRINGUP_CHUNK=8192 and the gate's walls env). Cells (EA1_CELLS,
``<case>|<history>``): a packed chunk exactly as test_packed_walls' ladder builds it (ladder_common.packed_ladder's
harness: ChunkDescriptor.packed for 4x2k, GluedChunk else, segment k in serving slot k reading the text from k x 4096,
the segments' order rotating every chunk, PACKED=on / PACKED_GLUED=on), or ``single|<history>``: the serving entry's
single path (tests/perf/test_ge2_host.Cell, runtime.prefill_chunk, PACKED=off); kinds EA1_KINDS (steady, resumed:
write_start = start + 128). Per cell and kind, sides off / on (GATHER_ENGINE_ALWAYS, call-time), each warmed first:
- walls: EA1_N rounds, each side once a round in a seeded random order (the real previous chunk untimed before every
  timed one): median per side, the per-round difference on - off (median), rounds where on is slower; the host
  enqueue (the clock to the last layer's enqueue) likewise; how many timed chunks ran the engine per side;
- bytes: the same chunk (fixed segment order, previous chunk re-run first) once a side with every layer's output read
  back: layers whose bytes differ (ea1_output_mismatch, summed over cells);
- device: EA1_PROF real-time-profiled chunks a side: the chunk's device ms (slowest chip) and per section (median);
- builds: program-cache entries added after both sides' warm-up (must be 0).
Writes EA1_OUT (json, default /scratch/$USER/ea1/ab.json) and prints a line a cell.

    <the gate's walls env> EA1_N=16 EA1_PROF=3 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_ea1_ab.py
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
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("EA1_CELLS", "EA1_N", "EA1_PROF", "EA1_OUT", "EA1_KINDS", "EA1_SEED")
BATCH_LAYERS = "executed"
CELLS = tuple(f"{c}|{h}" for c in ("4x2k", "4x1792s", "8x1k") for h in (51200, 131072, 262144)) + tuple(
    f"single|{h}" for h in (51200, 262144, 524288)
)
SIDES = ("off", "on")
SHIFT = 4096  # (test_packed_walls.SHIFT: lane k reads the text from k x SHIFT)


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _med(xs):
    return round(statistics.median(xs), 3) if xs else 0.0


def _digest(h) -> str | None:
    import torch

    import ttnn

    if h is None or not hasattr(h, "is_allocated"):
        return None
    hsh = hashlib.sha1()
    for t in ttnn.get_device_tensors(h):
        hsh.update(ttnn.to_torch(t).contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes())
    return hsh.hexdigest()


class Packed:
    """test_packed_walls' ladder chunk (ladder_common.packed_ladder's harness)."""

    def __init__(self, runtime, kv, mesh, layers, case, h, text):
        from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
        from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk

        self.runtime, self.mesh, self.layers, self.h, self.text = runtime, mesh, layers, h, text
        self.lens = L.CASES[case]
        self.replay = L.REPLAY
        self.make = (
            (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
            if case == "4x2k"
            else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
        )
        self.states = [runtime.state(kv, k) for k in range(len(self.lens))]
        self.it = 0
        self.dev = L._device
        self.phases = L._phases

    def run(self, prev: bool, ws: bool, mode: str = "wall", it: int | None = None) -> dict:
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import gather_engine
        from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
        from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

        model, lens, n = self.runtime.model, self.lens, len(self.lens)
        rot = self.it if it is None else it
        order = [(k + rot) % n for k in range(n)]
        segs, ids, sts = [], [], []
        for k in order:
            s = self.h - (lens[k] if prev else 0)
            w = s + self.replay if (ws and not prev) else None
            segs.append(Segment(k, s, s + lens[k], w))
            ids.append(self.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
            sts.append(self.states[k])
        desc = self.make(segs)
        inp = PD.make_input(self.mesh, desc, ids)  # (the engine's H2D: before the clock)
        model.sync()
        digests = []
        if mode == "prof":
            profiler.enable(self.mesh, rt=True)
            profiler.set_layer(None)
        gather_engine.HOST_S.clear()
        out = {}
        t0 = time.time()
        try:
            nat = PD.ids_from_input(self.mesh, inp, desc)
            on_layer = (lambda i, h: digests.append((i, _digest(h)))) if mode == "digest" else None
            PD.run_chunk(model, desc, nat, sts, self.layers, last=False, on_layer=on_layer, inp=inp)
            out["host"] = (time.time() - t0) * 1e3
            model.sync()
            out["wall"] = (time.time() - t0) * 1e3
            out["engine"] = int("init" in gather_engine.HOST_S)
            out["hostbd"] = {k: (round(v[0] * 1e3, 3), v[1]) for k, v in gather_engine.HOST_S.items()}
            if mode == "prof":
                profiler.signpost("end")
                profiler.finish_rt()
                pr = profiler.result()
                out["device"] = self.dev(pr)
                out["sections"] = {k: round(v, 3) for k, v in self.phases(pr).items()}
            out["digests"] = digests
        finally:
            if mode == "prof":
                profiler.disable()
            ttnn.deallocate(inp)
        if it is None and not prev:
            self.it += 1
        return out


class Single:
    """The serving entry's single path (tests/perf/test_ge2_host.Cell), steady or resumed."""

    def __init__(self, ge2, runtime, kv, mesh, layers, h):
        ids = PositionGolden(S, h, CHUNK).tokens()
        self.cells = {ws: ge2.Cell(runtime, kv, mesh, layers, h, CHUNK, ws, ids) for ws in (False, True)}

    def run(self, prev: bool, ws: bool, mode: str = "wall", it=None) -> dict:
        r = dict(self.cells[ws].run(prev, mode))
        r["engine"] = int(r.get("chunks", 0) > 0)
        if mode == "digest":
            r["digests"] = [d for d in r.get("digests", []) if d[0] != "table"]
        return r


@pytest.mark.timeout(4 * 3600)
def test_ea1_ab(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_ge2_host as GE2
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "EA.1 measures DECODER_SKIP=decode"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cells = _env_list("EA1_CELLS", CELLS)
    kinds = _env_list("EA1_KINDS", ("steady", "resumed"))
    n_rounds = int(os.environ.get("EA1_N", "16"))
    n_prof = int(os.environ.get("EA1_PROF", "3"))
    rng = random.Random(int(os.environ.get("EA1_SEED", "1")))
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
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("EA1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/ea1/ab.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "rounds": n_rounds, "prof": n_prof, "sides": SIDES}}

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    mism, builds = 0, 0
    t_all = time.time()
    try:
        for name in cells:
            case, h = name.split("|")[0], int(name.split("|")[1])
            single = case == "single"
            cell = Single(GE2, runtime, kv, mesh_device, layers, h) if single else None
            if not single:
                cell = Packed(runtime, kv, mesh_device, layers, case, h, text)
            ctx = ExitStack()
            ctx.enter_context(packed("off" if single else "on"))
            if not single:
                ctx.enter_context(_pc.switch("PACKED_GLUED", "on"))
            with ctx:
                for kind in kinds:
                    ws = kind == "resumed"
                    key = f"{kind}|{name}"
                    res = {s: {"walls": [], "host": [], "engine": 0} for s in SIDES}
                    for side in SIDES:
                        with _pc.switch("GATHER_ENGINE_ALWAYS", side):

                            def one():
                                cell.run(True, ws)
                                return round(cell.run(False, ws)["wall"], 1)

                            res[side]["warm"] = warm_up(mesh_device, one).get("warm")
                    e0 = cache_entries(mesh_device)
                    seq = []  # (side, wall, host) of every timed chunk in run order
                    for _ in range(n_rounds):
                        for side in rng.sample(SIDES, len(SIDES)):
                            with _pc.switch("GATHER_ENGINE_ALWAYS", side):
                                cell.run(True, ws)
                                r = cell.run(False, ws)
                            res[side]["walls"].append(round(r["wall"], 2))
                            res[side]["host"].append(round(r["host"], 2))
                            res[side]["engine"] += r["engine"]
                            seq.append((side, round(r["wall"], 2), round(r["host"], 2), r.get("hostbd")))
                    # bytes: the same chunk (fixed order) once a side, its previous chunk re-run first
                    dig = {}
                    for side in SIDES:
                        with _pc.switch("GATHER_ENGINE_ALWAYS", side):
                            cell.run(True, ws, it=0)
                            dig[side] = cell.run(False, ws, "digest", it=0)["digests"]
                    a, b = dig["off"], dig["on"]
                    nm = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
                    mism += nm
                    for side in SIDES:
                        dv, secs = [], []
                        with _pc.switch("GATHER_ENGINE_ALWAYS", side):
                            for _ in range(n_prof):
                                cell.run(True, ws)
                                r = cell.run(False, ws, "prof")
                                dv.append(r.get("device", 0.0))
                                secs.append(r.get("sections", {}))
                        res[side]["device"] = _med(dv)
                        res[side]["device_runs"] = [round(x, 3) for x in dv]
                        res[side]["sections"] = {
                            k: _med([s.get(k, 0.0) for s in secs]) for k in sorted({k for s in secs for k in s})
                        }
                    e1 = cache_entries(mesh_device)
                    nb = -1 if e0 is None or e1 is None else e1 - e0
                    builds = max(builds, nb)
                    diffs = [y - x for x, y in zip(res["off"]["walls"], res["on"]["walls"])]
                    hd = [y - x for x, y in zip(res["off"]["host"], res["on"]["host"])]
                    m = {s: _med(res[s]["walls"]) for s in SIDES}
                    row = {
                        **res,
                        "median": m,
                        "diff_median": _med(diffs),
                        "median_gain": round(m["off"] - m["on"], 3),
                        "on_slower": sum(d > 0 for d in diffs),
                        "rounds": len(diffs),
                        "host_diff_median": _med(hd),
                        "device_diff": round(res["on"]["device"] - res["off"]["device"], 3),
                        "mismatch": nm,
                        "layers": len(a),
                        "builds": nb,
                        "seq": seq,
                    }
                    report[key] = row
                    tag = f"{kind}_{case}_p{h}"
                    metrics.record(f"ea1_wall_off_ms_{tag}", m["off"])
                    metrics.record(f"ea1_wall_on_ms_{tag}", m["on"])
                    metrics.record(f"ea1_wall_diff_ms_{tag}", row["diff_median"])
                    metrics.record(f"ea1_device_diff_ms_{tag}", row["device_diff"])
                    print(
                        f"EA1 {key}: wall off {m['off']:.2f} on {m['on']:.2f} ms, on - off (paired median) "
                        f"{row['diff_median']:+.2f} ms, on slower {row['on_slower']}/{row['rounds']}; host "
                        f"{row['host_diff_median']:+.2f}; device off {res['off']['device']:.2f} on "
                        f"{res['on']['device']:.2f} ({row['device_diff']:+.2f}); engine chunks off "
                        f"{res['off']['engine']} on {res['on']['engine']}; layers differing {nm}/{len(a)}; builds {nb}",
                        flush=True,
                    )
                    dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"EA1 A/B -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("ea1_output_mismatch", mism)
    metrics.record("ea1_program_builds", builds)
    assert mism == 0, f"EA.1: {mism} layer outputs differ off vs on"
    assert builds <= 0, f"program builds after warm-up: {builds}"

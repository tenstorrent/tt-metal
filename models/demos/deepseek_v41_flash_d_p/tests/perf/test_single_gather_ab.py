# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GS.1 (OWNER 2026-12-01): a single request's history gathers on GE.1's gather engine (SINGLE_GATHER_ENGINE,
tt/single_gather.py) off vs on in ONE load.

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode; the load's chunk: BRINGUP_CHUNK=8192 or 5120).
Cells: single requests at GS_POS (default 139264, 524288, 1024000), each test_section_jitter.SingleCell's steady chunk
(the REAL previous chunk [h - chunk, h) untimed first, then the chunk at h, through begin_chunk / embed / layer). Sides
(GS_SIDES; default off: SINGLE_GATHER_ENGINE=off, on: SINGLE_GATHER_ENGINE=on + SINGLE_GATHER_ENGINE_MIN_HIST=0, the
engine at every rung) through packed_common.switch, each warmed first. Per cell:
- walls: GS_N (12) rounds, each side once a round in ABBA order (no stamps, no profiler): the unprofiled wall's median;
- exposed history work (device clock stamps, GS_STAMPED (6) rounds): off = the serial prefetch at the engram wait
  (TtDS41Model.prefetch_history: every source's pack + gather); on = the engine's begin (the first source's pack + the
  table) + each region's packs after its own steps (end_own -> end_compute) + each region's overrun (the engine's stop
  past the compute's end) + the drains at the readers; worst chip a run, median over runs. The tails (the chunk's own
  periods at L2 / L8 / L14) are the same on both sides and not counted;
- device ms (GS_PROF (5) rt-profiled runs a side): the slowest chip's total over every section (test_section_jitter's
  booking), median; also without the history_gather section (the engine's launches / signals / drains: K-83, the
  real-time profiler books a program on the gather sub-device over the region's span);
- output bytes: one run a side of the SAME chunk (the previous chunk re-run first) with every layer's output digest:
  the layers whose bytes differ off vs on (gs_output_mismatch, summed over cells; asserted 0).
Recorded (tag c<chunk>_p<pos>): gs_wall_{off,on}_ms_*, gs_wall_gain_ms_*, gs_exposed_{off,on}_ms_*,
gs_exposed_gain_ms_*, gs_device_{off,on}_ms_*, gs_device_nohg_{off,on}_ms_*, gs_regions_on_*, gs_output_mismatch,
gs_program_builds (program-cache entries added during the timed rounds), gs_table (markdown).

    BRINGUP_CHUNK=8192 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc \\
        DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_single_gather_ab.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import statistics
import time

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

_pc = importlib.reload(_pc)

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("GS_POS", "GS_SIDES", "GS_N", "GS_STAMPED", "GS_PROF", "GS_RAW")
BATCH_LAYERS = "executed"
BATCH_MAX_SEQ = 1032192
POS = (139264, 524288, 1024000)
SIDES = (
    ("off", (("SINGLE_GATHER_ENGINE", "off"),)),
    ("on", (("SINGLE_GATHER_ENGINE", "on"), ("SINGLE_GATHER_ENGINE_MIN_HIST", "0"))),
)


def _knob(name: str, default):
    v = os.environ.get(name, "").strip()
    return type(default)(v) if v else default


def _sides() -> tuple:
    """GS_SIDES (diagnostic): ``off:KEY=VAL+KEY=VAL,on:...``."""
    v = os.environ.get("GS_SIDES", "").strip()
    if not v:
        return SIDES
    out = []
    for part in [p for p in v.split(",") if p.strip()]:
        name, _, kv = part.partition(":")
        sets = tuple(tuple(x.split("=", 1)) for x in kv.split("+") if "=" in x)
        for k, _ in sets:
            assert k in settings.table, f"GS_SIDES: unknown setting {k}"
        out.append((name.strip(), sets))
    assert [n for n, _ in out] == ["off", "on"], "GS_SIDES: two sides, off then on"
    return tuple(out)


class _Side:
    def __init__(self, sets):
        from contextlib import ExitStack

        self.st, self.sets = ExitStack(), sets

    def __enter__(self):
        for k, val in self.sets:
            self.st.enter_context(_pc.switch(k, val))
        return self

    def __exit__(self, *exc):
        return self.st.__exit__(*exc)


def _record(name: str, value) -> None:
    """The metric under both names (with and without the text tag, as test_gather_engine_ab)."""
    metrics.record(name, value)
    tok = os.environ.pop("BRINGUP_POS_TOKENS", None)
    try:
        metrics.record(name, value)
    finally:
        if tok is not None:
            os.environ["BRINGUP_POS_TOKENS"] = tok


def _q(xs: list, q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _med(xs: list) -> float:
    return statistics.median(xs) if xs else 0.0


class Serial:
    """Device clock stamps (compute core) around the serial history work outside the regions: off's
    TtDS41Model.prefetch_history, on's single_gather.begin (wrapped once; active while ``on``). The drains are in
    gather_hide.DRAIN_LOG."""

    def __init__(self, monkeypatch, model):
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, single_gather

        self.on, self.log = False, []
        me = self
        mesh = model.mesh

        def wrap(orig, label):
            def fn(*a, **k):
                st = gather_hide.stamps(mesh) if (me.on and history_gather.TRACE is not None) else None
                t0 = st("compute") if st is not None else None
                try:
                    return orig(*a, **k)
                finally:
                    if st is not None:
                        me.log.append((label, t0, st("compute")))

            return fn

        cls = type(model)
        monkeypatch.setattr(cls, "prefetch_history", wrap(cls.prefetch_history, "prefetch"))
        monkeypatch.setattr(single_gather, "begin", wrap(single_gather.begin, "begin"))


class Cell:
    """A single request's steady chunk at h (test_section_jitter.SingleCell with the load's chunk)."""

    def __init__(self, model, mesh, layers, h: int, chunk: int):
        self.model, self.mesh, self.layers, self.h, self.chunk = model, mesh, layers, h, chunk
        ids = PositionGolden(S, h, chunk).tokens()
        self.prev_t, self.cur_t = ids[h - chunk : h], ids[h : h + chunk]
        self.state = model.new_state(h + chunk)
        self.ghz = None

    def run(self, prev: bool, mode: str = "wall", serial=None):
        import torch

        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, single_gather

        model = self.model
        tokens, start = (self.prev_t, self.h - self.chunk) if prev else (self.cur_t, self.h)
        model.sync()
        st, bounds, digests = None, [], []
        if mode == "stamps":
            st = gather_hide.stamps(self.mesh)
            if self.ghz is None:
                from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz

                gather_hide.warm_stamps(self.mesh)
                self.ghz = _ghz(self.mesh, st)
            gather_hide.LOG.clear()
            gather_hide.DRAIN_LOG.clear()
            serial.log.clear()
            serial.on = True
            history_gather.TRACE = []
        if mode == "prof":
            profiler.enable(self.mesh, rt=True)
            history_gather.TRACE = []
            profiler.set_layer(None)
            profiler.signpost("chunk_input")
        r0 = dict(single_gather.STATS)
        t0 = time.time()
        out = {}
        try:
            model.begin_chunk(tokens, start, last=False)
            h = model.embed(tokens)
            bounds.append(ttnn._ttnn.get_device_operation_id())
            for i in self.layers:
                h2 = model.layer(i, h, start, self.state)
                model.free(h)
                h = h2
                bounds.append(ttnn._ttnn.get_device_operation_id())
                if mode == "digest":
                    hsh = hashlib.sha1()
                    ts = h.tensors() if hasattr(h, "tensors") else ([h] if hasattr(h, "is_allocated") else [])
                    for t in ts:
                        for d in ttnn.get_device_tensors(t):
                            hsh.update(ttnn.to_torch(d).contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes())
                    digests.append((i, hsh.hexdigest() if ts else None))
            model.free(h)
            single_gather.finish()  # (a chunk's slots all drained: no-op when its readers ran)
            model.sync()
            out["wall"] = (time.time() - t0) * 1e3
            out["regions"] = single_gather.STATS["regions"] - r0["regions"]
            if mode == "stamps":
                clocks = st.read()
                ghz = self.ghz
                ms = lambda t, a, b: max(0, int(t[b]) - int(t[a])) / ghz / 1e6  # noqa: E731
                n = len(clocks)
                ser = [sum(ms(t, a, b) for _, a, b in serial.log) for t in clocks]
                drains = [sum(ms(t, a, b) for _, a, b in gather_hide.DRAIN_LOG) for t in clocks]
                over, packs, comp = [0.0] * n, [0.0] * n, [0.0] * n
                for reg in gather_hide.LOG:
                    get = lambda k: next((v for kd, _, v in reg if kd == k), None)  # noqa: E731
                    s0, eo, ec, eg = get("start"), get("end_own"), get("end_compute"), get("end_gather")
                    eo = ec if eo is None else eo
                    for c, t in enumerate(clocks):
                        over[c] += ms(t, ec, eg)
                        packs[c] += ms(t, eo, ec)
                        comp[c] += ms(t, s0, eo)
                per = [ser[c] + drains[c] + over[c] + packs[c] for c in range(n)]
                w = max(range(n), key=lambda c: per[c])
                out.update(
                    exposed=per[w],
                    serial=ser[w],
                    drains=drains[w],
                    over=over[w],
                    packs=packs[w],
                    compute=max(comp),
                    n_regions=len(gather_hide.LOG),
                    drain_each=[(int(s), round(ms(clocks[w], a, b), 3)) for s, a, b in gather_hide.DRAIN_LOG],
                    serial_each=[(k, round(ms(clocks[w], a, b), 3)) for k, a, b in serial.log],
                    plan=dict(single_gather.LAST_PLAN),
                )
            if mode == "prof":
                profiler.signpost("end")
                profiler.finish_rt()
                res = profiler.result()
                tot, nohg = {}, {}
                for sec, d in res["kernel_ns_dev"].items():
                    for c, ns in d.items():
                        tot[c] = tot.get(c, 0.0) + ns
                        if sec != "history_gather":
                            nohg[c] = nohg.get(c, 0.0) + ns
                out["device"] = max(tot.values()) / 1e6 if tot else 0.0
                out["device_nohg"] = max(nohg.values()) / 1e6 if nohg else 0.0
                out["sections"] = {sec: round(max(d.values()) / 1e6, 3) for sec, d in res["kernel_ns_dev"].items() if d}
            if mode == "digest":
                out["digests"] = digests
        finally:
            if mode in ("stamps", "prof"):
                history_gather.TRACE = None
            if mode == "stamps":
                serial.on = False
            if mode == "prof":
                profiler.disable()
        return out

    def free(self):
        self.state.free()


def _cell(cell, mesh, name: str, n: int, n_st: int, n_prof: int, serial) -> dict:
    sides = _sides()
    res = {
        s: {"walls": [], "stamped": [], "device": [], "device_nohg": [], "regions": [], "sections": []}
        for s, _ in sides
    }
    for sname, val in sides:
        with _Side(val):

            def one():
                cell.run(True)
                return round(cell.run(False)["wall"], 1)

            w = warm_up(mesh, one)
            assert w["warm"], f"{name} {sname}: not warm"
            cell.run(True)
            cell.run(False, "stamps", serial=serial)  # (the stamps' programs once)
            cell.run(True)
            cell.run(False, "prof")  # (one profiled run discarded)
    e0 = cache_entries(mesh)
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine

    def order(k: int):
        return sides if k % 2 == 0 else tuple(reversed(sides))

    for k in range(n):
        for sname, val in order(k):
            with _Side(val):
                cell.run(True)
                gather_engine.HOST_S.clear()
                r = cell.run(False)
                res[sname]["walls"].append(round(r["wall"], 2))
                res[sname]["regions"].append(r["regions"])
                if sname == "on":
                    res["host_on"] = {kk: (round(v[0] * 1e3, 3), v[1]) for kk, v in gather_engine.HOST_S.items()}
    for k in range(n_st):
        for sname, val in order(k):
            with _Side(val):
                cell.run(True)
                res[sname]["stamped"].append(cell.run(False, "stamps", serial=serial))
    e1 = cache_entries(mesh)
    for k in range(n_prof):
        for sname, val in order(k):
            with _Side(val):
                cell.run(True)
                pr = cell.run(False, "prof")
                res[sname]["device"].append(round(pr["device"], 3))
                res[sname]["device_nohg"].append(round(pr["device_nohg"], 3))
                res[sname]["sections"].append(pr["sections"])
    for sname, val in sides:
        with _Side(val):
            cell.run(True)
            res[sname]["digests"] = cell.run(False, "digest")["digests"]
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    return res


def _summary(res: dict) -> dict:
    out = {}
    for sname in ("off", "on"):
        d = res[sname]
        stp = d["stamped"]
        out[sname] = dict(
            wall=_med(d["walls"]),
            wall_p10=_q(d["walls"], 0.1),
            wall_p90=_q(d["walls"], 0.9),
            exposed=_med([x["exposed"] for x in stp]),
            serial=_med([x["serial"] for x in stp]),
            drains=_med([x["drains"] for x in stp]),
            over=_med([x["over"] for x in stp]),
            packs=_med([x["packs"] for x in stp]),
            compute=_med([x["compute"] for x in stp]),
            n_regions=_med([x["n_regions"] for x in stp]),
            regions=_med(d["regions"]),
            device=_med(d["device"]),
            device_p90=_q(d["device"], 0.9),
            device_nohg=_med(d["device_nohg"]),
            drain_each=stp[-1].get("drain_each") if stp else None,
            serial_each=stp[-1].get("serial_each") if stp else None,
            plan=stp[-1].get("plan") if stp else None,
        )
    a, b = res["off"]["digests"], res["on"]["digests"]
    out["mismatch"] = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    out["mismatch_layers"] = [x[0] for x, y in zip(a, b) if x != y]
    out["layers"] = len(a)
    out["builds"] = res["builds"]
    out["host_on"] = res.get("host_on")
    secs = {}
    for s_ in ("off", "on"):
        for run in res[s_].get("sections") or []:
            for k, v in (run or {}).items():
                secs.setdefault(k, {}).setdefault(s_, []).append(v)
    out["sections"] = {
        k: (round(_med(v.get("off", [])), 3), round(_med(v.get("on", [])), 3)) for k, v in sorted(secs.items())
    }
    return out


def _row(name: str, sm: dict) -> str:
    off, on = sm["off"], sm["on"]
    return (
        f"| {name} | {off['wall']:.2f} | {on['wall']:.2f} | {off['wall'] - on['wall']:+.2f} | {off['device']:.2f} | "
        f"{on['device']:.2f} | {off['device'] - on['device']:+.2f} | {off['device_nohg']:.2f} / {on['device_nohg']:.2f} | "
        f"{off['exposed']:.2f} | {on['exposed']:.2f} ({on['serial']:.2f} + {on['packs']:.2f} + {on['over']:.2f} + "
        f"{on['drains']:.2f}) | {off['exposed'] - on['exposed']:+.2f} | {on['regions']:.0f} | {sm['mismatch']} |"
    )


HEAD = (
    "| cell | wall off | wall on | wall gain | device off | device on | device gain | device w/o history_gather "
    "off / on | exposed off | exposed on (begin + packs + overrun + drains) | exposed gain | regions on | layers "
    "differing |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


@mesh_parametrize(timeout_s=3 * 3600)
def test_single_gather_ab(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    assert settings.get("DECODER_SKIP") == "decode", "GS.1 measures DECODER_SKIP=decode"
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP

    chunk = int(S.data["target"]["chunk"])
    v = os.environ.get("GS_POS", "").strip()
    pos = [int(x) for x in v.split(",") if x.strip()] if v else list(POS)
    n, n_st, n_prof = _knob("GS_N", 12), _knob("GS_STAMPED", 6), _knob("GS_PROF", 5)
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // chunk) * chunk
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", "1")
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, chunk, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    for h in pos:
        assert h + chunk <= model.max_seq, f"{h} + {chunk} past the load's max_seq {model.max_seq}"
    serial = Serial(monkeypatch, model)
    print(f"GS1 chunk {chunk}, positions {pos}, N {n}, stamped {n_st}, profiled {n_prof}", flush=True)
    raw, sums, rows = {}, {}, []
    t0 = time.time()
    try:
        for h in pos:
            name = f"c{chunk}_p{h}"
            cell = Cell(model, mesh_device, layers, h, chunk)
            try:
                res = _cell(cell, mesh_device, name, n, n_st, n_prof, serial)
            finally:
                cell.free()
            raw[name] = res
            sm = sums[name] = _summary(res)
            rows.append(_row(name, sm))
            print(HEAD + "\n" + rows[-1], flush=True)
            print(
                f"GS1 {name}: on drains {sm['on']['drain_each']}, serial {sm['on']['serial_each']} / off "
                f"{sm['off']['serial_each']}, plan {sm['on']['plan']}, host ms (calls) {sm['host_on']}, builds "
                f"{sm['builds']}, mismatch layers {sm['mismatch_layers']}, sections (off, on) {sm['sections']}",
                flush=True,
            )
    finally:
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        path = os.environ.get("GS_RAW", "").strip() or f"/tmp/gs1_single_ab_c{chunk}.json"
        try:
            with open(path, "w") as f:
                json.dump({"raw": raw, "sums": sums}, f, default=str)
            print(f"GS1 raw -> {path}", flush=True)
        except OSError as e:
            print(f"GS1 raw not written ({path}): {e}", flush=True)
    mism, builds = 0, 0
    for name, sm in sums.items():
        off, on = sm["off"], sm["on"]
        _record(f"gs_wall_off_ms_{name}", round(off["wall"], 2))
        _record(f"gs_wall_on_ms_{name}", round(on["wall"], 2))
        _record(f"gs_wall_gain_ms_{name}", round(off["wall"] - on["wall"], 2))
        _record(f"gs_exposed_off_ms_{name}", round(off["exposed"], 3))
        _record(f"gs_exposed_on_ms_{name}", round(on["exposed"], 3))
        _record(f"gs_exposed_gain_ms_{name}", round(off["exposed"] - on["exposed"], 3))
        _record(f"gs_device_off_ms_{name}", round(off["device"], 3))
        _record(f"gs_device_on_ms_{name}", round(on["device"], 3))
        _record(f"gs_device_nohg_off_ms_{name}", round(off["device_nohg"], 3))
        _record(f"gs_device_nohg_on_ms_{name}", round(on["device_nohg"], 3))
        _record(f"gs_regions_on_{name}", on["regions"])
        mism += sm["mismatch"]
        builds += max(0, sm["builds"])
    _record("gs_output_mismatch", mism)
    _record("gs_program_builds", builds)
    tb = HEAD + "\n" + "\n".join(rows)
    metrics.record("gs_table", tb)
    print("\n" + tb + f"\nGS1 total {time.time() - t0:.0f} s", flush=True)
    assert mism == 0, f"GS.1: {mism} layer outputs differ off vs on"

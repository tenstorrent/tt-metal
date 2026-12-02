# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HG.1 (OWNER 2026-12-01, after Phase 1): the distribution of the per-section device times of steady chunks, to place
the history_gather / indexer_keys spikes (2-5 ms on one rung a run) the Phase 1 ladders showed. Measurement only.

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode, as the ladder). Cells (case x rung, JITTER_CELLS):
    lanes4x2k   p131072, p1024000   four 2048-token segments, each its own serving slot at h (ChunkDescriptor.packed,
                                    as test_packed_walls' ladder path lanes4x2k)
    lanes4x1792s p786432            four 1792-token segments + a 1024-token split piece (GluedChunk, path lanes4x1792s)
    single8192  p524288             one 8192-token chunk through begin_chunk / layer (test_skip_positions' _point)
Per cell: testing/profile.warm_up, then N (JITTER_N, default 40) iterations, each exactly as the ladder's: the REAL
previous chunk (untimed, synced) and the timed chunk (wall: the engine input made before the clock, the sync after the
last layer), then the previous chunk again and the same timed chunk under the real-time profiler with
history_gather.TRACE on (as the ladder's profiled run: the gather stamps run too; one profiled run is discarded first,
it builds the stamps' programs). The packed segments' order rotates
every chunk (ladder_common.packed_ladder). The time budget (JITTER_BUDGET_S, default 1500 s for the cells) is split
over the cells left; a cell stops early (>= JITTER_MIN_N runs) when its share is spent.

Per profiled run: every real-time record (per program, per chip) charged to (section, layer, chip): the section is the
signpost range (as profiler.charge_rt), the layer the device-operation-id range between run_chunk's on_layer calls
("pre": the ids readback / begin_chunk / embedding before layer 0); a section's run value = its slowest chip (profiler kernel_ns); the
chunk total = the slowest chip's sum (ladder_common._device). For the focus sections (history_gather, indexer_keys)
also each chip's longest program and its TRACE entry (kind, source layer, lane). Packed cells also give the gathers'
EXPOSED time per chip from the device clock stamps of the gather_hide regions (gather_hide.LOG, test_packed_walls'
rule: the compute's launch stalls behind a gather + max(0, last gather end - compute end)): the real-time profiler
cannot book a program on the gather sub-device beside the compute (DS41-331), so the history_gather section is what it
booked, the stamps what the chunk waited for.

Per cell and section: median, p90, max, spikes (> 2 x median, sections with median >= 0.05 ms), per spike the chip
(mesh row, col), the layer(s) carrying the excess over the section's median layer split, the program, whether the
chip repeats; chip-level spikes (a chip's section > 2 x that chip's median); the wall and chunk total with and without
a spike. Metrics: jitter_runs_<cell>, jitter_<cell>_<section>_{median,p90,max,spikes}, jitter_<cell>_{wall,device}_*,
jitter_table (markdown). Raw per-run data: JITTER_RAW (default /tmp/hg1_section_jitter.json).

    BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_section_jitter.py
"""

from __future__ import annotations

import bisect
import importlib
import json
import os
import time
from collections import Counter, defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request: take this file's)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("JITTER_N", "JITTER_MIN_N", "JITTER_CELLS", "JITTER_BUDGET_S", "JITTER_RAW")
BATCH_LAYERS = "executed"  # F285: a performance measurement: the layers it executes (0-20 under decode)
BATCH_MAX_SEQ = 1032192  # the longest rung: 1024000 + a chunk
SHIFT = 4096  # segment k reads the text from k x SHIFT (as the packed ladder)
REPLAY = 128
CELLS = ("lanes4x2k_p131072", "lanes4x2k_p1024000", "lanes4x1792s_p786432", "single8192_p524288")
LENS = {
    "lanes4x2k": (2048, 2048, 2048, 2048),
    "lanes4x1792s": (1792, 1792, 1792, 1792, 1024),
    "lanes8x1k": (1024,) * 8,  # PK8.1: eight 1024-token requests (4 chips each)
}
FOCUS = ("history_gather", "indexer_keys")
SPIKE_X = 2.0  # a spike: > SPIKE_X x the median
MIN_MED_MS = 0.05  # sections below this median are not spike-counted (a 2x of a few us is noise)


def _knob(name: str, default):
    v = os.environ.get(name, "").strip()
    return type(default)(v) if v else default


def _cells() -> list:
    v = os.environ.get("JITTER_CELLS", "").strip()
    cells = [c for c in v.split(",") if c.strip()] if v else list(CELLS)
    for c in cells:
        case, _ = c.rsplit("_p", 1)
        assert case in LENS or case == "single8192", f"unknown cell {c} (cases {sorted(LENS)} + single8192)"
    return cells


def _corr(a: list, b: list) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else 0.0


def _q(xs: list, q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ------------------------------------------------------------------------------------------------ one profiled run
def _attribute(pr: dict, bounds: list, layers: list, trace: list) -> dict:
    """The rt records of one profiled run -> {"cells": {(section, layer, chip): ns}, "top": {section: {chip: (ns, id,
    label)}}}. Sections as profiler.charge_rt (the signpost ranges; the last, still open one is dropped)."""
    recs, chip_of, marks = pr.get("rt_records") or {}, pr.get("dev_to_chip") or {}, pr.get("markers") or []
    mids = [m[0] for m in marks]
    tr = sorted((a, b, k, src, lane) for k, src, lane, a, b in (trace or []))
    tra = [t[0] for t in tr]

    def label(i: int) -> str:
        for a, b, k, src, lane in tr[: bisect.bisect_right(tra, i)][::-1]:
            if a <= i < b:
                return f"{k} src L{src} lane {lane}"
        return "untraced"

    cells, top = defaultdict(float), defaultdict(dict)
    for i, chips in recs.items():
        k = bisect.bisect_right(mids, i) - 1
        if k < 0 or k >= len(marks) - 1 or marks[k][1] is None:
            continue
        sec = marks[k][1]
        j = bisect.bisect_right(bounds, i) - 1
        layer = "pre" if j < 0 else (layers[j] if j < len(layers) else "post")
        for d, e in chips.items():
            c = chip_of.get(int(d), int(d))
            cells[(sec, layer, c)] += e[0]
            if sec in FOCUS:
                cur = top[sec].get(c)
                if cur is None or e[0] > cur[0]:
                    top[sec][c] = (e[0], i, layer)
    tops = {
        sec: {c: (round(ns / 1e6, 3), i, lay, label(i)) for c, (ns, i, lay) in per.items()} for sec, per in top.items()
    }
    return {"cells": cells, "top": tops}


def _summarise(att: dict) -> dict:
    """{section: {chip: ms}}, {section: {layer: {chip: ms}}} (focus + sections the report splits), chip totals."""
    sec_chip = defaultdict(lambda: defaultdict(float))
    sec_layer = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    tot = defaultdict(float)
    for (sec, layer, c), ns in att["cells"].items():
        ms = ns / 1e6
        sec_chip[sec][c] += ms
        sec_layer[sec][str(layer)][c] += ms
        tot[c] += ms
    return {
        "sec_chip": {s: dict(v) for s, v in sec_chip.items()},
        "sec_layer": {s: {lay: dict(cv) for lay, cv in v.items()} for s, v in sec_layer.items()},
        "chip_total": dict(tot),
    }


def _exposed(log: list, clocks: list, ghz: float, bounds: list, layers: list) -> tuple:
    """gather_hide.LOG + the stamps' clocks -> ({chip: exposed gather ms}, {layer: {chip: ms}}) (test_packed_walls.
    _region_exposed's rule per chip: a compute launch's stall behind a gather (stamps "before" / "after") + max(0, last
    gather end - compute end) of every region; a region's layer: the one its first gather was launched in)."""
    out, per = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for reg in log:
        before, endc, layer = None, None, None
        for kind, _lane, v in reg:
            add = None
            if kind == "ids" and layer is None:
                j = bisect.bisect_right(bounds, v[0]) - 1
                layer = "pre" if j < 0 else str(layers[j] if j < len(layers) else "post")
            elif kind == "before":
                before = v
            elif kind == "after":
                add = (before, v)
            elif kind == "end_compute":
                endc = v
            elif kind == "end_gather":
                add = (endc, v)
            if add is not None:
                for c, t in enumerate(clocks):
                    ms = max(0, int(t[add[1]]) - int(t[add[0]])) / ghz / 1e6
                    out[c] += ms
                    per[layer][c] += ms
    return dict(out), {k: dict(v) for k, v in per.items()}


# ------------------------------------------------------------------------------------------------------ the cells
class PackedCell:
    """test_packed_walls' ladder chunk (ladder_common.packed_ladder's harness) with per-layer id bounds."""

    def __init__(self, runtime, kv, mesh, layers, case: str, h: int, text):
        from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk

        self.runtime, self.mesh, self.layers, self.h, self.text = runtime, mesh, layers, h, text
        self.lens = LENS[case]
        self.make = (
            (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
            if case == "lanes4x2k"
            else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
        )
        self.states = [runtime.state(kv, k) for k in range(len(self.lens))]
        self.it = 0
        self.ghz = None  # (the stamps' ticks a ns: test_packed_walls._ghz, once a cell)

    def run(self, prev: bool, prof: bool = False):
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import history_gather
        from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
        from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

        model, n, lens = self.runtime.model, len(self.lens), self.lens
        order = [(k + self.it) % n for k in range(n)]
        segs, ids, sts = [], [], []
        for k in order:
            s = self.h - (lens[k] if prev else 0)
            segs.append(Segment(k, s, s + lens[k], None))
            ids.append(self.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
            sts.append(self.states[k])
        desc = self.make(segs)
        inp = PD.make_input(self.mesh, desc, ids)  # (the engine's H2D: before the clock)
        model.sync()
        bounds = []
        st = None
        if prof:
            from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

            st = gather_hide.stamps(self.mesh)
            if st is not None and self.ghz is None:
                from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz

                gather_hide.warm_stamps(self.mesh)
                self.ghz = _ghz(self.mesh, st)
            gather_hide.LOG.clear()
            profiler.enable(self.mesh, rt=True)
            history_gather.TRACE = []
            profiler.set_layer(None)
        t0 = time.time()
        try:
            nat = PD.ids_from_input(self.mesh, inp, desc)
            bounds.append(ttnn._ttnn.get_device_operation_id())  # (the ids readback before it: "pre"; run_chunk's
            # begin_packed before layer 0 books to layer 0: run_chunk has no hook between them)

            def on_layer(i, h):
                bounds.append(ttnn._ttnn.get_device_operation_id())

            PD.run_chunk(model, desc, nat, sts, self.layers, last=False, on_layer=on_layer if prof else None, inp=inp)
            model.sync()
            wall = (time.time() - t0) * 1e3
            out = None
            if prof:
                profiler.signpost("end")
                profiler.finish_rt()
                log = list(gather_hide.LOG)
                exp = _exposed(log, st.read(), self.ghz, bounds, self.layers) if (st is not None and log) else ({}, {})
                out = (profiler.result(), list(history_gather.TRACE or []), exp, len(log))
        finally:
            if prof:
                history_gather.TRACE = None
                profiler.disable()
            ttnn.deallocate(inp)
        if not prev:
            self.it += 1
        return wall, bounds, out

    def free(self):
        pass


class SingleCell:
    """test_skip_positions._point's steady chunk (begin_chunk / embed / layer) with per-layer id bounds."""

    def __init__(self, model, mesh, layers, h: int):
        self.model, self.mesh, self.layers, self.h = model, mesh, layers, h
        ids = PositionGolden(S, h, CHUNK).tokens()
        self.prev_t, self.cur_t = ids[h - CHUNK : h], ids[h : h + CHUNK]
        self.state = model.new_state(h + CHUNK)

    def run(self, prev: bool, prof: bool = False):
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import history_gather

        model = self.model
        tokens, start = (self.prev_t, self.h - CHUNK) if prev else (self.cur_t, self.h)
        model.sync()
        bounds = []
        if prof:
            profiler.enable(self.mesh, rt=True)
            history_gather.TRACE = []
            profiler.set_layer(None)
            profiler.signpost("chunk_input")
        t0 = time.time()
        try:
            model.begin_chunk(tokens, start, last=False)
            h = model.embed(tokens)
            bounds.append(ttnn._ttnn.get_device_operation_id())
            for i in self.layers:
                h2 = model.layer(i, h, start, self.state)
                model.free(h)
                h = h2
                bounds.append(ttnn._ttnn.get_device_operation_id())
            model.free(h)
            model.sync()
            wall = (time.time() - t0) * 1e3
            out = None
            if prof:
                profiler.signpost("end")
                profiler.finish_rt()
                out = (profiler.result(), list(history_gather.TRACE or []), ({}, {}), 0)
        finally:
            if prof:
                history_gather.TRACE = None
                profiler.disable()
        return wall, bounds, out

    def free(self):
        self.state.free()


def _measure(cell, mesh, name: str, n_max: int, n_min: int, budget_s: float) -> dict:
    t_cell = time.time()

    def one_run():
        cell.run(True)
        w, _, _ = cell.run(False)
        return round(w, 1)

    w = warm_up(mesh, one_run)
    assert w["warm"], f"{name}: not warm after {len(w['walls'])} runs"
    cell.run(True)  # (one profiled run discarded: its gather stamps build their programs once, as warm-up)
    cell.run(False, prof=True)
    e0 = cache_entries(mesh)
    runs = []
    for r in range(n_max):
        if r >= n_min and time.time() - t_cell > budget_s:
            print(f"JITTER {name}: budget {budget_s:.0f} s spent after {r} runs", flush=True)
            break
        cell.run(True)
        wall, _, _ = cell.run(False)
        cell.run(True)
        wall_prof, bounds, (pr, trace, (exp, exp_layer), regions) = cell.run(False, prof=True)
        att = _attribute(pr, bounds, list(cell.layers), trace)
        sm = _summarise(att)
        tot = sm["chip_total"]
        slow = max(tot, key=tot.get) if tot else -1
        runs.append(
            {
                "wall": round(wall, 2),
                "wall_prof": round(wall_prof, 2),
                "device": round(tot.get(slow, 0.0), 3),
                "slowest_chip": slow,
                "sec_chip": sm["sec_chip"],
                "sec_layer": {s: v for s, v in sm["sec_layer"].items() if s in FOCUS or s.startswith("attention")},
                "chip_total": tot,
                "top": att["top"],
                "gathers": sum(1 for k, *_ in trace if k in ("gather", "tail")),
                "regions": regions,
                "exposed": exp,  # {chip: exposed gather ms} (stamps; packed cells under PACKED_GATHER_HIDE)
                "exposed_layer": exp_layer,  # {region's layer: {chip: ms}}
            }
        )
        hg = max(sm["sec_chip"].get("history_gather", {0: 0.0}).values())
        ik = max(sm["sec_chip"].get("indexer_keys", {0: 0.0}).values())
        print(
            f"JITTER {name} run {r}: wall {wall:.1f} (profiled {wall_prof:.1f}) ms, device {tot.get(slow, 0.0):.2f} "
            f"ms (chip {slow}), history_gather {hg:.2f}, indexer_keys {ik:.2f}, gathers exposed (stamps) "
            f"{max(exp.values(), default=0.0):.3f} ms worst chip, {regions} hide regions",
            flush=True,
        )
    e1 = cache_entries(mesh)
    return {
        "runs": runs,
        "warm_runs": len(w["walls"]),
        "builds": -1 if e0 is None or e1 is None else e1 - e0,
        "seconds": round(time.time() - t_cell, 1),
    }


# ------------------------------------------------------------------------------------------------------ analysis
def _chip_rc(c, cols: int) -> str:
    return f"{c} (r{c // cols} c{c % cols})" if isinstance(c, int) else str(c)


def analyse(name: str, res: dict, cols: int) -> dict:
    runs = res["runs"]
    secs = sorted({s for r in runs for s in r["sec_chip"]})
    out = {"name": name, "n": len(runs), "sections": {}, "builds": res.get("builds"), "seconds": res.get("seconds")}
    walls = [r["wall"] for r in runs]
    devs = [r["device"] for r in runs]
    for key, xs in (("wall", walls), ("wall_prof", [r["wall_prof"] for r in runs]), ("device", devs)):
        out[key] = {"median": _q(xs, 0.5), "p90": _q(xs, 0.9), "max": max(xs, default=0.0), "min": min(xs, default=0.0)}
    out["slowest_chip"] = dict(Counter(r["slowest_chip"] for r in runs).most_common(5))
    exw = [max(r.get("exposed", {}).values(), default=0.0) for r in runs]  # (the worst chip's exposed gathers)
    exl = [min(r.get("exposed", {}).values(), default=0.0) for r in runs]  # (the least chip's)
    out["exposed"] = {"median": _q(exw, 0.5), "p90": _q(exw, 0.9), "max": max(exw, default=0.0)}
    lays = sorted(
        {L for r in runs for L in r.get("exposed_layer", {})},
        key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0),
    )
    out["exposed_by_layer"] = {  # the median over runs of the worst chip's exposure in that layer's regions
        L: round(_q([max(r.get("exposed_layer", {}).get(L, {0: 0.0}).values()) for r in runs], 0.5), 3) for L in lays
    }
    out["exposed_least"] = {"median": _q(exl, 0.5), "p90": _q(exl, 0.9), "max": max(exl, default=0.0)}
    spike_runs = set()
    for s in secs:
        per_run = [max(r["sec_chip"].get(s, {0: 0.0}).values()) for r in runs]
        med = _q(per_run, 0.5)
        d = {"median": med, "p90": _q(per_run, 0.9), "max": max(per_run, default=0.0), "spikes": []}
        if med >= MIN_MED_MS:
            for ri, (r, v) in enumerate(zip(runs, per_run)):
                if v <= SPIKE_X * med:
                    continue
                chips = r["sec_chip"][s]
                c = max(chips, key=chips.get)
                sp = {
                    "run": ri,
                    "ms": round(v, 3),
                    "chip": c,
                    "chips_over": sorted(k for k, x in chips.items() if x > SPIKE_X * med),
                    "wall": r["wall"],
                    "device": r["device"],
                }
                lay = r["sec_layer"].get(s)
                if lay is not None:  # the layer(s) carrying the excess on that chip, over the section's median split
                    meds = {}
                    for L in {L for rr in runs for L in rr["sec_layer"].get(s, {})}:
                        meds[L] = _q([rr["sec_layer"].get(s, {}).get(L, {}).get(c, 0.0) for rr in runs], 0.5)
                    ex = sorted(((L, cv.get(c, 0.0) - meds.get(L, 0.0)) for L, cv in lay.items()), key=lambda x: -x[1])
                    sp["layers"] = [(L, round(x, 3)) for L, x in ex[:3] if x > 0.05]
                t = r["top"].get(s, {}).get(c)
                if t is not None:
                    sp["program"] = t
                d["spikes"].append(sp)
                if s in FOCUS:
                    spike_runs.add(ri)
            # chip-level: a chip's section time > SPIKE_X x that chip's own median
            chips_all = sorted({c for r in runs for c in r["sec_chip"].get(s, {})})
            cmed = {c: _q([r["sec_chip"].get(s, {}).get(c, 0.0) for r in runs], 0.5) for c in chips_all}
            cl = Counter()
            for r in runs:
                for c, x in r["sec_chip"].get(s, {}).items():
                    if cmed[c] >= MIN_MED_MS and x > SPIKE_X * cmed[c]:
                        cl[c] += 1
            d["chip_spikes"] = dict(cl.most_common())
            d["spike_chips"] = dict(Counter(sp["chip"] for sp in d["spikes"]).most_common())
        out["sections"][s] = d
    clean = [i for i in range(len(runs)) if i not in spike_runs]
    sp = sorted(spike_runs)
    out["focus_spike_runs"] = sp
    hg = [max(r["sec_chip"].get("history_gather", {0: 0.0}).values()) for r in runs]
    out["corr"] = {k: round(_corr(hg, xs), 2) for k, xs in (("wall", walls), ("device", devs), ("exposed", exw))}
    out["corr_exposed_wall"] = round(_corr(exw, walls), 2)
    for key, xs in (("wall", walls), ("device", devs), ("exposed", exw)):
        a = [xs[i] for i in sp]
        b = [xs[i] for i in clean]
        out[f"{key}_spiky_median"] = _q(a, 0.5) if a else None
        out[f"{key}_clean_median"] = _q(b, 0.5) if b else None
    out["cols"] = cols
    return out


def table(an: list) -> str:
    lines = ["## Per cell", ""]
    for a in an:
        lines += [
            f"### {a['name']}: {a['n']} profiled runs ({a['seconds']} s, program builds during the runs "
            f"{a['builds']})",
            "",
            f"- wall ms median {a['wall']['median']:.1f}, p90 {a['wall']['p90']:.1f}, max {a['wall']['max']:.1f} "
            f"(profiled run's wall median {a['wall_prof']['median']:.1f}); chunk device (slowest chip) median "
            f"{a['device']['median']:.2f}, p90 {a['device']['p90']:.2f}, max {a['device']['max']:.2f}; slowest chip "
            f"{a['slowest_chip']}",
            f"- runs with a focus-section spike: {len(a['focus_spike_runs'])} of {a['n']}; wall median spiky "
            f"{a['wall_spiky_median']} vs clean {a['wall_clean_median']}; device median spiky "
            f"{a['device_spiky_median']} vs clean {a['device_clean_median']}; gathers exposed (stamps, worst chip) "
            f"median {a['exposed']['median']:.3f}, p90 {a['exposed']['p90']:.3f}, max {a['exposed']['max']:.3f} ms, "
            f"spiky {a['exposed_spiky_median']} vs clean {a['exposed_clean_median']}",
            f"- gathers exposed on the least chip: median {a['exposed_least']['median']:.3f}, max "
            f"{a['exposed_least']['max']:.3f} ms; correlation of history_gather (profiler, slowest chip) with: "
            f"{a['corr']}; of the worst chip's exposed gathers with the wall: {a['corr_exposed_wall']}; exposed by region "
            f"layer (median, worst chip): {a['exposed_by_layer']}",
            "",
            "| section | median ms | p90 | max | spikes (> 2x median) | spike chips | chip-level spikes (chip: runs) |",
            "|---|---|---|---|---|---|---|",
        ]
        secs = sorted(a["sections"].items(), key=lambda kv: -kv[1]["median"])
        for s, d in secs:
            if d["median"] < 0.02 and not d["spikes"]:
                continue
            lines.append(
                f"| {s} | {d['median']:.3f} | {d['p90']:.3f} | {d['max']:.3f} | {len(d['spikes'])} | "
                f"{d.get('spike_chips', {})} | {d.get('chip_spikes', {})} |"
            )
        lines.append("")
        for s, d in secs:
            for sp in d["spikes"]:
                if s not in FOCUS and sp["ms"] - d["median"] < 0.5:
                    continue
                lines.append(
                    f"- spike {s} run {sp['run']}: {sp['ms']:.2f} ms (median {d['median']:.2f}) on chip "
                    f"{_chip_rc(sp['chip'], a['cols'])}, chips over 2x {sp['chips_over']}, excess layers "
                    f"{sp.get('layers')}, longest program {sp.get('program')}; wall {sp['wall']} device {sp['device']}"
                )
        lines.append("")
    return "\n".join(lines)


def _free_kv(runtime, kv):
    """The packed cells' slot states and the adapter KV cache (test_packed_walls._ladder's cleanup); returns None."""
    import ttnn

    if kv is None:
        return None
    for key in [k for k in runtime._states if k[0] == id(kv)]:
        try:
            runtime._states.pop(key).free()
        except Exception as e:  # noqa: BLE001
            print(f"state free: {e}")
    for t in kv.contract.by_config.values():
        if t.is_allocated():
            ttnn.deallocate(t)
    return None


# ---------------------------------------------------------------------------------------------------------- test
@mesh_parametrize(timeout_s=2 * 3600)
def test_section_jitter(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "HG.1 measures DECODER_SKIP=decode"
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP

    t_all = time.time()
    cells = _cells()
    n_max, n_min = _knob("JITTER_N", 40), _knob("JITTER_MIN_N", 10)
    budget = _knob("JITTER_BUDGET_S", 1500.0)
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // CHUNK) * CHUNK  # (test_packed_walls._cap: every slot one capacity, OV-62)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nslots = (
        max(len(LENS[c.rsplit("_p", 1)[0]]) for c in cells if not c.startswith("single"))
        if any(not c.startswith("single") for c in cells)
        else 1
    )
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nslots))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    cols = int(tuple(mesh_device.shape)[1])
    pos = [int(c.rsplit("_p", 1)[1]) for c in cells]
    for c, h in zip(cells, pos):
        assert h + CHUNK <= model.max_seq, f"{c}: {h} + {CHUNK} past the load's max_seq {model.max_seq}"
    text = PositionGolden(S, (nslots - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    print(f"JITTER cells {cells}, N {n_max} (min {n_min}), budget {budget:.0f} s, max_seq {model.max_seq}", flush=True)
    raw, an = {}, []
    kv = None
    t_cells = time.time()
    try:
        for ci, c in enumerate(cells):
            case, h = c.rsplit("_p", 1)
            h = int(h)
            left = budget - (time.time() - t_cells)
            share = max(60.0, left / (len(cells) - ci))
            if case == "single8192":  # (the environment's switches, as test_skip_positions' points)
                kv = _free_kv(runtime, kv)  # (the packed slots' memory back before the single state)
                cell = SingleCell(model, mesh_device, layers, h)
            else:
                if kv is None:
                    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
                cell = PackedCell(runtime, kv, mesh_device, layers, case, h, text)
            try:
                if case == "single8192":
                    res = _measure(cell, mesh_device, c, n_max, n_min, share)
                else:
                    with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                        res = _measure(cell, mesh_device, c, n_max, n_min, share)
            finally:
                cell.free()
            raw[c] = res
            a = analyse(c, res, cols)
            an.append(a)
            metrics.record(f"jitter_runs_{c}", a["n"])
            metrics.record(f"jitter_{c}_wall_median_ms", round(a["wall"]["median"], 2))
            metrics.record(f"jitter_{c}_wall_p90_ms", round(a["wall"]["p90"], 2))
            metrics.record(f"jitter_{c}_wall_max_ms", round(a["wall"]["max"], 2))
            metrics.record(f"jitter_{c}_device_median_ms", round(a["device"]["median"], 3))
            metrics.record(f"jitter_{c}_device_p90_ms", round(a["device"]["p90"], 3))
            metrics.record(f"jitter_{c}_device_max_ms", round(a["device"]["max"], 3))
            metrics.record(f"jitter_{c}_focus_spike_runs", len(a["focus_spike_runs"]))
            metrics.record(f"jitter_{c}_builds", a["builds"])
            for s, d in a["sections"].items():
                if s in FOCUS or d["median"] >= 1.0:
                    k = s.replace(".", "_")
                    metrics.record(f"jitter_{c}_{k}_median_ms", round(d["median"], 3))
                    metrics.record(f"jitter_{c}_{k}_p90_ms", round(d["p90"], 3))
                    metrics.record(f"jitter_{c}_{k}_max_ms", round(d["max"], 3))
                    metrics.record(f"jitter_{c}_{k}_spikes", len(d["spikes"]))
            print(table([a]), flush=True)
    finally:
        _free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        path = os.environ.get("JITTER_RAW", "").strip() or "/tmp/hg1_section_jitter.json"
        try:
            with open(path, "w") as f:
                json.dump({"cells": raw, "analysis": an}, f, default=str)
            print(f"JITTER raw -> {path}", flush=True)
        except OSError as e:
            print(f"JITTER raw not written ({path}): {e}", flush=True)
    tb = table(an)
    metrics.record("jitter_table", tb)
    print("\n" + tb + f"\nJITTER total {time.time() - t_all:.0f} s", flush=True)
    assert an and all(a["n"] > 0 for a in an), "a cell ran no profiled chunk"

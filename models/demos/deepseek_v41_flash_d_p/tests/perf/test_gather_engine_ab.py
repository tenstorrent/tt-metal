# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GE.1 (OWNER 2026-12-01): the device-side gather engine (PACKED_GATHER_ENGINE, tt/gather_engine.py) off vs on in ONE
load, and the engine's placement (column 11 vs row 0) beside each region type it may hide in.

test_gather_engine_ab (one model load, BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode, the gate's switches). Cells
(GE_CELLS, default lanes4x2k_p131072 / 262144 / 524288 / 786432 / 1024000, lanes4x1792s_p786432: test_section_jitter's
PackedCell, the walls' ladder chunk; the on side takes the engine per chunk by GATHER_ENGINE_MIN_HIST; GR.1, OV-115: a
cell name ending in "r", e.g. lanes4x2k_p1024000r, is the resumed path: write_start = start + 128 on the timed chunk). Sides off / on through packed_common.switch (PACKED_GATHER_ENGINE), each warmed
first. Per cell:
- walls: GE_N (20) rounds, each side once a round (the first side alternating round by round: ABBA) (the real previous chunk untimed, then the timed chunk, no stamps,
  no profiler): the unprofiled wall's median;
- exposed gathers: GE_STAMPED (8) rounds with the gather_hide device clock stamps (no profiler): per region the
  compute's launch stalls + the last gather's end past the compute end (test_packed_walls._region_exposed's rule), plus
  the serial sends at the deadlines (stamped around Hide.flush / Hide.before_keys / Keys.finish: off's leftover pieces
  and the key tails, on's drains and the key tails); worst chip a run, median over runs; per region type too;
- compute (overseer 2026-12-01): from the same stamped runs, the regions' compute spans (start to the compute's
  end, device clock) summed over the regions both sides stamped, worst chip a run; median and p90 over the runs;
- (diagnostic, K-83) GE_PROF (4) rt-profiled runs a side, every section but history_gather / indexer_keys (the
  sends), slowest chip, median (and p90);
- output bytes: one run a side of the SAME chunk (previous chunk re-run before each) with every layer's output read
  back: the layers whose bytes differ off vs on (ge_output_mismatch, summed over cells).
Recorded: ge_exposed_ms_{off,on}_p<pos>, ge_exposed_gain_ms_p<pos> (off - on), ge_wall_{off,on}_ms_p<pos>,
ge_wall_gain_ms_p<pos> (off - on), ge_compute_{off,on}_ms_p<pos> (stamped), ge_device_{off,on}_ms_p<pos> (rt,
diagnostic) (4x2k cells; the 4x1792s cell with the case in the name: ge_..._s1792_p786432), ge_compute_worse (cells
whose stamped compute median on exceeds off's by more than off's p90 - median), ge_wall_worse (the same rule on the
walls), ge_output_mismatch, ge_program_builds (during the rounds).

test_gather_engine_place (mesh only, after the model test in the same process): the engine (a 1M slot's history piece,
4 segments of 8 chips, the drain's rate alone) on column 11 vs row 0, alone and beside a stand-in of each region type
on the complementary grid (column 11: the 11 x 10 matmul grid; row 0: rows 1-9, 12 x 9): see that test's docstring.
Records ge_region_types_measured and ge_place_* (results/GE.1_report.md).

    BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import statistics
import time
from collections import defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "GE_CELLS",
    "GE_SIDES",
    "GE_N",
    "GE_STAMPED",
    "GE_PROF",
    "GE_RAW",
    "GE_PLACE_ROWS",
    "GE_PLACE_REPS",
    "GE_PLACE_RAW",
    "GE_SKIP_MODEL",
    "GE_SKIP_PLACE",
)
BATCH_LAYERS = "executed"
BATCH_MAX_SEQ = 1032192
SHIFT = 4096
CELLS = (
    "lanes4x2k_p131072",
    "lanes4x2k_p262144",
    "lanes4x2k_p524288",
    "lanes4x2k_p786432",
    "lanes4x2k_p1024000",
    "lanes4x1792s_p786432",
)
SIDES = (("off", (("PACKED_GATHER_ENGINE", "off"),)), ("on", (("PACKED_GATHER_ENGINE", "on"),)))


def _sides() -> tuple:
    """GE_SIDES (diagnostic): ``off:KEY=VAL+KEY=VAL,on:...`` (two sides named off / on; default: the engine off / on)."""
    v = os.environ.get("GE_SIDES", "").strip()
    if not v:
        return SIDES
    out = []
    for part in [p for p in v.split(",") if p.strip()]:
        name, _, kv = part.partition(":")
        sets = tuple(tuple(x.split("=", 1)) for x in kv.split("+") if "=" in x)
        for k, _ in sets:
            assert k in settings.table, f"GE_SIDES: unknown setting {k}"
        out.append((name.strip(), sets))
    assert [n for n, _ in out] == ["off", "on"], "GE_SIDES: two sides, off then on"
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


SEND_SECTIONS = ("history_gather", "indexer_keys")


def _knob(name: str, default):
    v = os.environ.get(name, "").strip()
    return type(default)(v) if v else default


def _record(name: str, value) -> None:
    """The gate's threshold names carry no text tag: the metric under both names (test_packed_walls)."""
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
    """Device clock stamps around the deadline sends (outside the regions, on the compute core): Hide.flush,
    Hide.before_keys and Keys.finish (wrapped once; active while ``on``)."""

    def __init__(self, monkeypatch):
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, owned_keys

        self.on, self.log = False, []
        me = self

        def wrap(cls, name):
            orig = getattr(cls, name)

            def fn(self_, *a, **k):
                st = gather_hide.stamps(self_.mesh) if (me.on and history_gather.TRACE is not None) else None
                t0 = st("compute") if st is not None else None
                try:
                    return orig(self_, *a, **k)
                finally:
                    if st is not None:
                        me.log.append((name, t0, st("compute")))

            monkeypatch.setattr(cls, name, fn)

        wrap(gather_hide.Hide, "flush")
        wrap(gather_hide.Hide, "before_keys")
        wrap(owned_keys.Keys, "finish")


def _regions(log: list, clocks: list, ghz: float) -> list:
    """[((stalls + past) per chip, compute span per chip)] a region (test_packed_walls._region_exposed's rule); the
    compute span from the region's start to the end of its own steps (``end_own``: the history packs a region carries
    after them are the same work on both sides, placed in different regions, and excluded)."""
    ms = lambda t, a, b: max(0, int(t[b]) - int(t[a])) / ghz / 1e6  # noqa: E731
    out = []
    for reg in log:
        endc = next(v for k, _, v in reg if k == "end_compute")
        endo = next((v for k, _, v in reg if k == "end_own"), endc)  # (the region's own steps; its packs after)
        endg = next(v for k, _, v in reg if k == "end_gather")
        start = next(v for k, _, v in reg if k == "start")
        stalls, before = [0.0] * len(clocks), None
        for k, _, v in reg:
            if k == "before":
                before = v
            elif k == "after":
                for c, t in enumerate(clocks):
                    stalls[c] += ms(t, before, v)
        out.append(
            (
                [stalls[c] + ms(t, endc, endg) for c, t in enumerate(clocks)],
                [ms(t, start, endo) for t in clocks],
            )
        )
    return out


class Tag:
    """The region keys in launch order (gather_hide's region entry points wrapped)."""

    def __init__(self, monkeypatch):
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

        self.keys, self.on = [], False
        me = self
        orig_e, orig_s = gather_hide.Hide._e_region, gather_hide.Split.region
        cur = {"k": None}
        o_att, o_tails, o_topk = gather_hide.Hide.attention, gather_hide.Hide.tails, gather_hide.Hide.topk
        o_score = gather_hide.Hide.score  # (GZ.1)

        def attention(self_, i, steps, key=None):
            cur["k"] = ("attn", i) if key is None else key
            return o_att(self_, i, steps, key=key)

        def tails(self_, block, steps):
            cur["k"] = ("tails", block.layer)
            return o_tails(self_, block, steps)

        def topk(self_, i, steps):
            cur["k"] = ("topk", i)
            return o_topk(self_, i, steps)

        def score(self_, i, steps, **kw):  # (GR.1: then=)
            cur["k"] = ("score", i)
            return o_score(self_, i, steps, **kw)

        def e_region(self_, key, steps, section, oob=None, **kw):
            if me.on and self_._e_live():
                me.keys.append(str(key))
            return orig_e(self_, key, steps, section, oob=oob, **kw)

        def s_region(self_, gathers, steps, section, after_last=False, cover=None, own=None):
            if me.on:
                me.keys.append(str(cur["k"]))
            return orig_s(self_, gathers, steps, section, after_last=after_last, cover=cover, own=own)

        monkeypatch.setattr(gather_hide.Hide, "attention", attention)
        monkeypatch.setattr(gather_hide.Hide, "tails", tails)
        monkeypatch.setattr(gather_hide.Hide, "topk", topk)
        monkeypatch.setattr(gather_hide.Hide, "score", score)
        monkeypatch.setattr(gather_hide.Hide, "_e_region", e_region)
        monkeypatch.setattr(gather_hide.Split, "region", s_region)


def _rtype(key: str) -> str:
    if "'score'" in key:  # (GZ.1)
        return "score"
    return "attn" if "'attn'" in key else ("dec" if "'dec'" in key else ("topk" if "'topk'" in key else "tails"))


def _run(cell, prev: bool, mode: str = "wall", it: int | None = None, serial=None, tag=None):
    """One chunk of ``cell`` (test_section_jitter.PackedCell's chunk). mode wall: the wall only; stamps: + the exposed
    gathers; prof: + the compute's device ms (slowest chip); digest: + every layer's output digest. ``it``: the lane
    rotation (default the cell's, advanced by a non-prev run)."""
    import torch

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    model, n, lens = cell.runtime.model, len(cell.lens), cell.lens
    rot = cell.it if it is None else it
    order = [(k + rot) % n for k in range(n)]
    segs, ids, sts = [], [], []
    for k in order:
        s = cell.h - (lens[k] if prev else 0)
        # GR.1 (OV-115): resumed = write_start start + 128 on the timed chunk (ladder_common.REPLAY), steady = None
        w = s + 128 if (getattr(cell, "resumed", False) and not prev) else None
        segs.append(Segment(k, s, s + lens[k], w))
        ids.append(cell.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
        sts.append(cell.states[k])
    desc = cell.make(segs)
    inp = PD.make_input(cell.mesh, desc, ids)
    model.sync()
    st, digests = None, []
    if mode == "stamps":
        st = gather_hide.stamps(cell.mesh)
        if cell.ghz is None:
            from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz

            gather_hide.warm_stamps(cell.mesh)
            cell.ghz = _ghz(cell.mesh, st)
        gather_hide.LOG.clear()
        gather_hide.DRAIN_LOG.clear()
        gather_hide.DRAIN_KINDS.clear()
        history_gather.TRACE = []
        serial.log.clear()
        serial.on = True
        tag.keys.clear()
        tag.on = True
    if mode == "prof":
        profiler.enable(cell.mesh, rt=True)
        profiler.set_layer(None)
        profiler.signpost("pre")

    def on_layer(i, h):
        if h is None or not hasattr(h, "is_allocated"):
            digests.append((i, None))
            return
        hsh = hashlib.sha1()
        for t in ttnn.get_device_tensors(h):
            hsh.update(ttnn.to_torch(t).contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes())
        digests.append((i, hsh.hexdigest()))

    t0 = time.time()
    out = {}
    try:
        nat = PD.ids_from_input(cell.mesh, inp, desc)
        PD.run_chunk(
            model, desc, nat, sts, cell.layers, last=False, on_layer=on_layer if mode == "digest" else None, inp=inp
        )
        out["host"] = (time.time() - t0) * 1e3  # (OV-110: the host's enqueue time a chunk, before the sync)
        model.sync()
        out["wall"] = (time.time() - t0) * 1e3
        if mode == "stamps":
            clocks = st.read()
            ms = lambda t, a, b: max(0, int(t[b]) - int(t[a])) / cell.ghz / 1e6  # noqa: E731
            regs = _regions(list(gather_hide.LOG), clocks, cell.ghz)
            ser = [sum(ms(t, a, b) for _, a, b in serial.log) for t in clocks]
            ser_kinds = defaultdict(list)
            for name_, a, b in serial.log:
                ser_kinds[name_].append(round(max(ms(t, a, b) for t in clocks), 3))
            per_chip = [sum(r[0][c] for r in regs) + ser[c] for c in range(len(clocks))]
            w = max(range(len(per_chip)), key=lambda c: per_chip[c])
            log_keys = [next((lane for kd, lane, _ in reg if kd == "key"), None) for reg in gather_hide.LOG]
            keys = [
                lk if lk is not None else (tag.keys[i] if i < len(tag.keys) else "?") for i, lk in enumerate(log_keys)
            ]
            by_type = defaultdict(float)
            for k, r in zip(keys, regs):
                by_type[_rtype(k)] += r[0][w]
            out.update(
                exposed=per_chip[w],
                regions=sum(r[0][w] for r in regs),
                serial=ser[w],
                compute=sum(r[1][w] for r in regs),
                by_type=dict(by_type),
                n_regions=len(regs),
                keys=keys,
                serial_kinds=dict(ser_kinds),
                per_region=[(k, round(r[0][w], 3), round(r[1][w], 3)) for k, r in zip(keys, regs)],
                spans=[(k, [round(x, 4) for x in r[1]]) for k, r in zip(keys, regs)],
                plan={
                    k: v
                    for k, v in gather_hide.LAST_PLAN.items()
                    if k in ("est_ms", "cover_dec", "pieces", "deadlines", "order", "piece_est", "piece_ready")
                },
                # GZ.1: every deadline drain (source, kind, worst-chip ms) in launch order
                drains=[
                    (int(s_), kd, round(max(ms(t, a, b) for t in clocks), 3))
                    for (s_, a, b), kd in zip(gather_hide.DRAIN_LOG, gather_hide.DRAIN_KINDS)
                ],
            )
        if mode == "prof":
            profiler.signpost("end")
            profiler.finish_rt()
            res = profiler.result()
            per = defaultdict(float)
            for sec, d in res["kernel_ns_dev"].items():
                if sec in SEND_SECTIONS:
                    continue
                for c, ns in d.items():
                    per[c] += ns
            out["device"] = max(per.values()) / 1e6 if per else 0.0
            out["sections"] = {
                sec: round(max(d.values()) / 1e6, 3) for sec, d in res["kernel_ns_dev"].items() if d
            }  # (diagnostic: each section's slowest chip)
        if mode == "digest":
            out["digests"] = digests
    finally:
        if mode == "stamps":
            history_gather.TRACE = None
            serial.on = False
            tag.on = False
        if mode == "prof":
            profiler.disable()
        ttnn.deallocate(inp)
    if not prev and it is None:
        cell.it += 1
    return out


def _cell(cell, mesh, name: str, n: int, n_st: int, n_prof: int, serial, tag) -> dict:
    sides = _sides()
    res = {s: {"walls": [], "host": [], "stamped": [], "device": [], "digests": None} for s, _ in sides}
    for sname, val in sides:  # (every side warm: its programs built before any timed round)
        with _Side(val):

            def one():
                _run(cell, True)
                return round(_run(cell, False)["wall"], 1)

            w = warm_up(mesh, one)
            assert w["warm"], f"{name} {sname}: not warm"
            _run(cell, True)
            _run(cell, False, "stamps", serial=serial, tag=tag)  # (the stamps' programs once)
    e0 = cache_entries(mesh)
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine

    def order(k: int):  # (ABBA: the side that runs first alternates round by round, no order bias)
        return sides if k % 2 == 0 else tuple(reversed(sides))

    for k in range(n):
        for sname, val in order(k):
            with _Side(val):
                _run(cell, True)
                gather_engine.HOST_S.clear()
                r_ = _run(cell, False)
                res[sname]["walls"].append(round(r_["wall"], 2))
                res[sname]["host"].append(round(r_["host"], 2))
                # (diagnostic: the engine's host ms a chunk by kind, the last round's)
                res[f"host_{sname}"] = {k: (round(v[0] * 1e3, 3), v[1]) for k, v in gather_engine.HOST_S.items()}
    for k in range(n_st):
        for sname, val in order(k):
            with _Side(val):
                _run(cell, True)
                res[sname]["stamped"].append(_run(cell, False, "stamps", serial=serial, tag=tag))
    e1 = cache_entries(mesh)
    for k in range(n_prof):
        for sname, val in order(k):
            with _Side(val):
                _run(cell, True)
                pr = _run(cell, False, "prof")
                res[sname]["device"].append(round(pr["device"], 3))
                res[sname].setdefault("sections", []).append(pr.get("sections"))
    rot = cell.it
    for sname, val in sides:  # (the same chunk both sides: the previous chunk re-run first)
        with _Side(val):
            _run(cell, True, it=rot)
            res[sname]["digests"] = _run(cell, False, "digest", it=rot)["digests"]
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    return res


def _occ(spans: list) -> dict:
    """{(region key, its occurrence): per-chip compute spans} of one stamped run."""
    seen, out = defaultdict(int), {}
    for k, v in spans:
        out[(k, seen[k])] = v
        seen[k] += 1
    return out


def _stamp_compute(res: dict) -> tuple:
    """Overseer 2026-12-01 (2): the compute of the gather-hide regions by the device clock stamps (start to the
    compute's end, per chip), summed over the regions BOTH sides stamped in every run (a region with no gather on one
    side is not stamped there), the worst chip a run: {side: [ms a run]}, the common keys."""
    runs = {s_: [_occ(x.get("spans") or []) for x in res[s_]["stamped"]] for s_, _ in SIDES}
    common = None
    for s_, _ in SIDES:
        for r in runs[s_]:
            common = set(r) if common is None else common & set(r)
    common = sorted(common or (), key=str)
    out = {}
    for s_, _ in SIDES:
        vals = []
        for r in runs[s_]:
            nch = max((len(r[k]) for k in common), default=0)
            vals.append(max((sum(r[k][c] for k in common) for c in range(nch)), default=0.0))
        out[s_] = vals
    return out, common


def _drains(stp: list) -> dict:
    """GZ.1: per deadline (kind + source) the drain's worst-chip ms, median over the stamped runs."""
    per = defaultdict(list)
    for x in stp:
        for s_, kd, v in x.get("drains") or []:
            per[f"{kd}{s_}"].append(v)
    return {k: round(_med(v), 3) for k, v in per.items()}


def _summary(name: str, res: dict) -> dict:
    out = {}
    sc, common = _stamp_compute(res)
    for sname, _ in SIDES:
        d = res[sname]
        stp = d["stamped"]
        out[sname] = dict(
            wall=_med(d["walls"]),
            wall_p10=_q(d["walls"], 0.1),
            wall_p90=_q(d["walls"], 0.9),
            host=_med(d.get("host") or [0.0]),
            exposed=_med([x["exposed"] for x in stp]),
            regions=_med([x["regions"] for x in stp]),
            serial=_med([x["serial"] for x in stp]),
            compute=_med([x["compute"] for x in stp]),
            by_type={
                t: _med([x["by_type"].get(t, 0.0) for x in stp]) for t in ("attn", "dec", "topk", "tails", "score")
            },
            drains=_drains(stp),
            n_regions=_med([x["n_regions"] for x in stp]),
            device=_med(d["device"]),
            device_p90=_q(d["device"], 0.9),
            scomp=_med(sc[sname]),
            scomp_p90=_q(sc[sname], 0.9),
            scomp_runs=[round(x, 3) for x in sc[sname]],
        )
    out["common_regions"] = len(common)
    a, b = res["off"]["digests"], res["on"]["digests"]
    out["mismatch"] = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    out["layers"] = len(a)
    out["builds"] = res["builds"]
    out["host_on"] = res.get("host_on")
    out["host_off"] = res.get("host_off")
    out["serial_kinds"] = {s_: res[s_]["stamped"][-1].get("serial_kinds") for s_, _ in SIDES if res[s_]["stamped"]}
    out["per_region"] = {s_: res[s_]["stamped"][-1].get("per_region") for s_, _ in SIDES if res[s_]["stamped"]}
    out["plan_on"] = res["on"]["stamped"][-1].get("plan") if res["on"]["stamped"] else None
    secs = {}  # (diagnostic) per section: the median of the profiled runs' slowest chip, off / on
    for s_, _ in SIDES:
        for run in res[s_].get("sections") or []:
            for k, v in (run or {}).items():
                secs.setdefault(k, {}).setdefault(s_, []).append(v)
    out["sections"] = {
        k: (round(_med(v.get("off", [])), 3), round(_med(v.get("on", [])), 3)) for k, v in sorted(secs.items())
    }
    return out


def _report(name: str, sm: dict) -> str:
    off, on = sm["off"], sm["on"]
    lines = [
        f"## {name}",
        "",
        "| side | wall median (p10-p90) | exposed (regions + serial) | regions: attn / dec / topk / tails | "
        "compute spans in regions | stamped compute, common regions (worst chip; median, p90) | "
        "rt-profiled device ms (diagnostic; p90) |",
        "|---|---|---|---|---|---|---|",
    ]
    for sname, d in (("off", off), ("on", on)):
        bt = d["by_type"]
        lines.append(
            f"| {sname} | {d['wall']:.2f} ({d['wall_p10']:.1f}-{d['wall_p90']:.1f}) | {d['exposed']:.2f} "
            f"({d['regions']:.2f} + {d['serial']:.2f}) | {bt['attn']:.2f} / {bt['dec']:.2f} / {bt['topk']:.2f} / "
            f"{bt['tails']:.2f} (score {bt.get('score', 0.0):.2f}; drains {d.get('drains')}) | {d['compute']:.2f} ({d['n_regions']:.0f} regions) | {d['scomp']:.3f} "
            f"({d['scomp_p90']:.3f}) | {d['device']:.2f} ({d['device_p90']:.2f}) |"
        )
    lines.append(
        f"\nexposed gain {off['exposed'] - on['exposed']:+.2f} ms, wall gain {off['wall'] - on['wall']:+.2f} ms, "
        f"stamped compute {on['scomp'] - off['scomp']:+.3f} ms over {sm['common_regions']} common regions (on - off; "
        f"runs off {off['scomp_runs']}, on {on['scomp_runs']}), rt-profiled device {on['device'] - off['device']:+.2f} "
        f"ms (on - off, diagnostic: K-83); host enqueue ms a chunk (OV-110, median) off {off['host']:.2f} on "
        f"{on['host']:.2f}; layers differing off vs on {sm['mismatch']} of "
        f"{sm['layers']}; program builds during the timed rounds {sm['builds']}; the engine's host ms (calls) a "
        f"chunk: on {sm.get('host_on')}, off {sm.get('host_off')}; serial sends by kind (worst chip, ms, the last stamped run): "
        f"{sm.get('serial_kinds')}; per region (key, exposed, compute; worst chip, the last stamped run): "
        f"{sm.get('per_region')}; the engine's plan {sm.get('plan_on')}; profiled sections (off, on) "
        f"{sm.get('sections')}"
    )
    return "\n".join(lines)


@mesh_parametrize(timeout_s=3 * 3600)
def test_gather_engine_ab(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    if os.environ.get("GE_SKIP_MODEL") == "1":
        pytest.skip("GE_SKIP_MODEL=1")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "GE.1 measures DECODER_SKIP=decode"
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP

    SJ = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_section_jitter")
    try:  # (the resident runner keeps helper modules of an earlier request: take this tree's)
        SJ = importlib.reload(SJ)
    except ImportError:
        pass
    v = os.environ.get("GE_CELLS", "").strip()
    cells = [c for c in v.split(",") if c.strip()] if v else list(CELLS)
    n, n_st, n_prof = _knob("GE_N", 20), _knob("GE_STAMPED", 8), _knob("GE_PROF", 4)
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // CHUNK) * CHUNK
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nslots = max(len(SJ.LENS[c.rsplit("_p", 1)[0]]) for c in cells)
    # GR.1 (OV-115): a cell name ending in "r" (lanes4x2k_p1024000r) is the RESUMED path (every segment a request's first
    # chunk after a prefix hit: write_start = start + 128, the bounded replay); without it the steady (carry) path
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nslots))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    pos = [int(c.rsplit("_p", 1)[1].rstrip("r")) for c in cells]
    text = PositionGolden(S, (nslots - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    serial, tag = Serial(monkeypatch), Tag(monkeypatch)
    print(f"GE1 cells {cells}, N {n}, stamped {n_st}, profiled {n_prof}", flush=True)
    raw, out, sums = {}, [], {}
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    t0 = time.time()
    try:
        for c in cells:
            case, h = c.rsplit("_p", 1)
            cell = SJ.PackedCell(runtime, kv, mesh_device, layers, case, int(h.rstrip("r")), text)
            cell.resumed = h.endswith("r")  # (GR.1, OV-115)
            with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                res = _cell(cell, mesh_device, c, n, n_st, n_prof, serial, tag)
            raw[c] = res
            sm = sums[c] = _summary(c, res)
            rep = _report(c, sm)
            out.append(rep)
            print(rep, flush=True)
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        path = os.environ.get("GE_RAW", "").strip() or "/tmp/ge1_engine_ab.json"
        try:
            with open(path, "w") as f:
                json.dump({"raw": raw, "sums": sums}, f, default=str)
            print(f"GE1 raw -> {path}", flush=True)
        except OSError as e:
            print(f"GE1 raw not written ({path}): {e}", flush=True)
    worse, wworse, mism, builds = 0, 0, 0, 0
    for c, sm in sums.items():
        case, p = c.rsplit("_p", 1)
        rs = "_resumed" if p.endswith("r") else ""  # (GR.1, OV-115)
        p = p.rstrip("r")
        tag_ = {"lanes4x2k": f"p{p}", "lanes8x1k": f"8x1k_p{p}"}.get(case, f"s1792_p{p}") + rs  # (PK8.1: 8 x 1024)
        off, on = sm["off"], sm["on"]
        _record(f"ge_exposed_ms_off_{tag_}", round(off["exposed"], 3))
        _record(f"ge_exposed_ms_on_{tag_}", round(on["exposed"], 3))
        _record(f"ge_exposed_gain_ms_{tag_}", round(off["exposed"] - on["exposed"], 3))
        _record(f"ge_wall_off_ms_{tag_}", round(off["wall"], 2))
        _record(f"ge_wall_on_ms_{tag_}", round(on["wall"], 2))
        _record(f"ge_wall_gain_ms_{tag_}", round(off["wall"] - on["wall"], 2))
        _record(f"ge_device_off_ms_{tag_}", round(off["device"], 3))
        _record(f"ge_device_on_ms_{tag_}", round(on["device"], 3))
        _record(f"ge_compute_off_ms_{tag_}", round(off["scomp"], 3))
        _record(f"ge_compute_on_ms_{tag_}", round(on["scomp"], 3))
        # overseer 2026-12-01 (2): worse by the stamped compute (the rt-profiled sections mis-book two sub-devices,
        # K-83: a diagnostic only); (3): no rung's wall may get worse
        if on["scomp"] > off["scomp"] + max(0.0, off["scomp_p90"] - off["scomp"]):
            worse += 1
        if on["wall"] > off["wall"] + max(0.0, off["wall_p90"] - off["wall"]):
            wworse += 1
        mism += sm["mismatch"]
        builds += max(0, sm["builds"])
    _record("ge_compute_worse", worse)
    _record("ge_wall_worse", wworse)
    _record("ge_output_mismatch", mism)
    _record("ge_program_builds", builds)
    print("\n\n".join(out) + f"\nGE1 total {time.time() - t0:.0f} s", flush=True)
    assert mism == 0, f"GE.1: {mism} layer outputs differ off vs on"


# ---------------------------------------------------------------------------------------------------- placement bench
class _Clock:
    """The chip wall clock into a slot from one core (ttnn.chunk_program kind STAMP, tt/gather_hide.Stamps' program on
    any core): per core a plan, per call a slot."""

    SLOTS = 512

    def __init__(self, mesh):
        import ttnn

        self.mesh, self.n, self.plans = mesh, 0, {}
        self.buf = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.SLOTS, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def __call__(self, core) -> int:
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import K_STAMP
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import native_plan

        core = (int(core[0]), int(core[1]))
        plan = self.plans.get(core)
        if plan is None:
            plan = self.plans[core] = native_plan(self.mesh, K_STAMP, list(core))
        i = self.n % self.SLOTS
        self.n += 1
        ttnn.bringup.ds41.chunk_program([self.buf], plan, [i])  # (PK8.1: the model's native_plan is the fork's)
        return i

    def read(self) -> list:
        import torch

        import ttnn

        out = []
        for d in ttnn.get_device_tensors(self.buf):
            t = ttnn.to_torch(d).reshape(self.SLOTS, 16).to(torch.int64) & 0xFFFFFFFF
            out.append((t[:, 1] << 32) | t[:, 0])
        return out


def _standins(mesh, comp, place: str) -> dict:
    """{region type: (description, fn(k) running k ops on ``comp``) or (None, reason)}: a stand-in of each region type
    the engine may hide in, on the compute side's cores. projections: the stock 2D-multicast matmul (in1 down every
    column from the top row, in0 along the rows) at the attention's shapes on the 11 x 10 grid; no matmul (stock,
    grouped_matmul, the forks' max_grid) places its grid off (0, 0), so not beside row 0. attention + indexer: the
    index top-k (ttnn.bringup.ds41.topk_large_indices, sub_core_grids) over 1M-position scores. index-key decode (DRAM-bound):
    a streaming eltwise pass over DRAM (sub_core_grids), as the decodes' DRAM-bound rows."""
    import torch

    import ttnn

    g = torch.Generator().manual_seed(7)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    out = {}
    if place == "col11":
        a = ttnn.from_torch(
            torch.randn(1, 1, 2048, 4096, generator=g),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        b = ttnn.from_torch(
            torch.randn(1, 1, 4096, 8192, generator=g),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
            in0_block_w=4,
            out_subblock_h=1,
            out_subblock_w=4,
            per_core_M=7,
            per_core_N=24,
            transpose_mcast=False,
            fused_activation=None,
        )
        ckc = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2)

        def proj(k):
            for _ in range(k):
                ttnn.deallocate(
                    ttnn.matmul(
                        a, b, program_config=cfg, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )

        out["projections"] = ("2D-mcast matmul [2048, 4096] x [4096, 8192] bf8 HiFi2 on 11 x 10", proj)
    else:
        out["projections"] = (
            None,
            "no matmul places its grid off (0, 0) (stock 2D / 1D configs, grouped_matmul, the forks' max_grid): "
            "row 0 beside a projection needs a matmul with an offset start core",
        )
    s = ttnn.from_torch(
        torch.randn(1, 1, 32, 262144, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )

    def topk(k):
        for _ in range(k):
            r = ttnn.bringup.ds41.topk_large_indices(s, k=512, sub_core_grids=comp)
            for t in r if isinstance(r, (list, tuple)) else [r]:
                ttnn.deallocate(t)

    out["attention+indexer"] = ("index top-k (topk_large_indices) over [32, 262144] bf16 scores", topk)
    x = ttnn.from_torch(
        torch.randn(1, 1, 8192, 8192, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )

    def dram(k):
        for _ in range(k):
            ttnn.deallocate(ttnn.multiply(x, 1.0009765625, memory_config=ttnn.DRAM_MEMORY_CONFIG, sub_core_grids=comp))

    out["index-key decode"] = ("DRAM-bound eltwise pass over [8192, 8192] bf16 (128 MB in, 128 MB out)", dram)
    return out


@mesh_parametrize(timeout_s=3600)
def test_gather_engine_place(mesh_device):
    """The engine (one 1M-slot history piece: 4 segments of 8 chips, 320 B records, R = GE_PLACE_ROWS (8192) rows an
    owner; the whole piece walked by one region launch, no STOP) on column 11 vs row 0, alone and beside a stand-in of
    each region type on the complementary grid (column 11 -> the 11 x 10 matmul grid, row 0 -> rows 1-9, 12 x 9).
    Device clock stamps on one chip each run (every chip's worst kept): the compute span alone and beside the engine
    (its slowdown, ms and %), the engine's span alone (a drain) and beside (launch to its end; the bytes a chip
    receives / span: its rate, GB/s). The stand-ins run ~1.5x the engine's alone span. Both sides on NOC 0 for their
    DRAM reads (the engine's kernels: RISCV_0 default; the ops' readers: RISCV_0 default), the engine's fabric writes
    and the ops' writers / multicasts on their own defaults (results/GE.1_report.md)."""
    if mesh_device is None:
        pytest.skip("device test")
    if os.environ.get("GE_SKIP_PLACE") == "1":
        pytest.skip("GE_SKIP_PLACE=1")
    import torch

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_gather_engine_op import HP, _dest, place_split
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_engine import Engine
    from models.demos.deepseek_v41_flash_d_p.tt.owned_gather import links

    mesh = mesh_device
    cores.init_caps(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    R = _knob("GE_PLACE_ROWS", 8192)
    reps = _knob("GE_PLACE_REPS", 3)
    g = torch.Generator().manual_seed(11)
    srcs = [
        ttnn.from_torch(
            torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g),
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        for _ in range(4)
    ]
    out_t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n * R, HP]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    dest = _dest(n, [n // 4] * 4)
    mb_chip = (n - 1) * R * HP / 1e6  # (a chip receives its segment's rows from every other chip)
    clk = _Clock(mesh)
    ghz = None
    table, measured = {}, defaultdict(set)
    for place in ("col11", "row0"):
        eng = Engine(mesh, links(), place)
        mgr, comp = place_split(mesh, eng)
        sc = eng.signal_core
        hc = (int(eng.cores[0].x), int(eng.cores[0].y))
        tab = [eng.piece(out_t, R, 0, HP, [(srcs[k], 0, R) for k in range(4)], dest, 0, 0, 60.0)]
        if ghz is None:
            t0 = time.perf_counter()
            a = clk(sc)
            ttnn.synchronize_device(mesh)
            time.sleep(0.2)
            t1 = time.perf_counter()
            b = clk(sc)
            ttnn.synchronize_device(mesh)
            ghz = float(int(clk.read()[0][b]) - int(clk.read()[0][a])) / ((t1 - t0) * 1e9)

        def span(c, a, b):
            return max(0, int(c[b]) - int(c[a])) / ghz / 1e6

        def engine_alone():
            eng.write_table(tab)
            a = clk(sc)
            eng.drain(1, 1)
            b = clk(sc)
            ttnn.synchronize_device(mesh)
            return max(span(c, a, b) for c in clk.read())

        engine_alone()
        e_alone = statistics.median([engine_alone() for _ in range(reps)])
        print(f"[GE.1 place] {place}: engine alone {e_alone:.3f} ms ({mb_chip / e_alone:.1f} GB/s a chip)", flush=True)
        table[(place, "alone")] = dict(engine_ms=e_alone, gbs=mb_chip / e_alone)
        for rtype, (desc, fn) in _standins(mesh, comp, place).items():
            if desc is None:
                print(f"[GE.1 place] {place} {rtype}: not measured: {fn}", flush=True)
                table[(place, rtype)] = dict(note=fn)
                continue

            def region(k: int, with_engine: bool):
                """(compute span, the drain's span after the STOP: what the engine had left) worst chip, ms."""
                if with_engine:
                    eng.write_table(tab)
                mesh.load_sub_device_manager(mgr)
                try:
                    a = clk(sc)
                    if with_engine:
                        eng.region(1)
                    fn(k)
                    b = clk(sc)
                    if with_engine:
                        eng.signal(2)  # (STOP at the compute's end: the engine ran beside it, at most a quantum past)
                finally:
                    mesh.clear_loaded_sub_device_manager()
                d0 = d1 = None
                if with_engine:
                    d0 = clk(sc)
                    eng.drain(1, 1)
                    d1 = clk(sc)
                ttnn.synchronize_device(mesh)
                cl = clk.read()
                comp_ms = max(span(c, a, b) for c in cl)
                drain_ms = max(span(c, d0, d1) for c in cl) if with_engine else None
                return comp_ms, drain_ms

            try:
                region(1, False)
                one = statistics.median([region(1, False)[0] for _ in range(reps)])
                # (the compute ~0.6 x the engine's alone span: the engine is still sending at the STOP, so the bytes it
                # sent beside the compute = all - what the drain sends at the alone rate)
                k = max(1, int(round(0.6 * e_alone / max(one, 1e-3))))
                region(k, True)
                alone = statistics.median([region(k, False)[0] for _ in range(reps)])
                both = [region(k, True) for _ in range(reps)]
            except Exception as e:  # noqa: BLE001 (a stand-in the op refuses on this grid: recorded, not measured)
                print(f"[GE.1 place] {place} {rtype}: stand-in failed: {e}", flush=True)
                table[(place, rtype)] = dict(note=f"stand-in failed: {str(e)[:300]}")
                continue
            c_b = statistics.median([x[0] for x in both])
            d_b = statistics.median([x[1] for x in both])
            sent = max(0.0, mb_chip - d_b * mb_chip / e_alone)  # (MB a chip received beside the compute)
            row = dict(
                standin=desc,
                ops=k,
                compute_alone_ms=alone,
                compute_beside_ms=c_b,
                slowdown_ms=c_b - alone,
                slowdown_pct=100.0 * (c_b - alone) / alone if alone else 0.0,
                drain_after_ms=d_b,
                mb_beside=sent,
                gbs=sent / c_b if c_b else 0.0,
                engine_alone_ms=e_alone,
                gbs_alone=mb_chip / e_alone,
            )
            table[(place, rtype)] = row
            measured[rtype].add(place)
            print(
                f"[GE.1 place] {place} {rtype} ({desc}, {k} ops): compute {alone:.3f} -> {c_b:.3f} ms "
                f"({row['slowdown_ms']:+.3f} ms, {row['slowdown_pct']:+.1f} %); engine beside: {sent:.1f} of "
                f"{mb_chip:.1f} MB a chip in the compute's {c_b:.3f} ms ({row['gbs']:.1f} GB/s; alone "
                f"{mb_chip / e_alone:.1f}), drain after {d_b:.3f} ms",
                flush=True,
            )
            metrics.record(
                f"ge_place_{place}_{rtype.replace('+', '_').replace(' ', '_').replace('-', '_')}_gbs",
                round(row["gbs"], 2),
            )
            metrics.record(
                f"ge_place_{place}_{rtype.replace('+', '_').replace(' ', '_').replace('-', '_')}_slowdown_pct",
                round(row["slowdown_pct"], 2),
            )
        metrics.record(f"ge_place_{place}_alone_gbs", round(mb_chip / e_alone, 2))
        mesh.remove_sub_device_manager(mgr)
    both = [t for t, p in measured.items() if {"col11", "row0"} <= p]
    _record("ge_region_types_measured", len(both))
    print(f"[GE.1 place] region types with both placements measured: {both}", flush=True)
    path = os.environ.get("GE_PLACE_RAW", "").strip() or "/tmp/ge1_place.json"
    with open(path, "w") as f:
        json.dump({f"{p}|{t}": v for (p, t), v in table.items()}, f, default=str)
    print(f"GE1 place raw -> {path}", flush=True)
    for t in srcs + [out_t]:
        ttnn.deallocate(t)

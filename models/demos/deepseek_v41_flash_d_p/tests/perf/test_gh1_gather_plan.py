# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GH.1 (OWNER 2026-12-01): why a packed chunk's history gathers are exposed, per gather_hide region, and the A/B of
the plan's fixes in ONE load. Diagnostic, not gated.

One model load (BATCH_SHARED; layers 0-20 under DECODER_SKIP=decode, the gate's switches). Cells (GH1_CELLS, default
lanes4x2k_p131072, lanes4x2k_p1024000, lanes4x1792s_p786432: test_section_jitter's PackedCell, the walls' ladder chunk).
Sides (GH1_SIDES: ``name:KEY=VAL+KEY=VAL,...``; default ``base:`` = the environment's settings): call-time settings
put through packed_common.switch (the frozen snapshot and the environment) for the side's calls.

Per cell: every side warmed (testing/profile.warm_up), then GH1_N (default 12) rounds; a round runs every side once in
turn (the real previous chunk untimed, then the timed chunk: the walls' wall, no stamps), and GH1_STAMPED (default 6)
rounds more with the gather_hide device clock stamps on (history_gather.TRACE = [] without the profiler) record per
region: its key (("attn", i), ("topk", i), ("tails", i), ("dec",)), its history pieces (item j: source, rows a..b an
owner, estimated ms), its key-send pieces (source, rows), the plan's cover, the compute span, the stalls and the last
gather's end past the compute (each chip; exposed = stalls + past, test_packed_walls._region_exposed's rule), plus
gather_hide.LAST_PLAN. Printed: per side the walls' median, the stamped exposure (worst chip a run, median), and per
region the median over the stamped runs of the worst chip's exposure / compute / planned ms.

    BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gh1_gather_plan.py
"""

from __future__ import annotations

import importlib
import json
import os
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("GH1_CELLS", "GH1_SIDES", "GH1_N", "GH1_STAMPED", "GH1_RAW")
BATCH_LAYERS = "executed"
BATCH_MAX_SEQ = 1032192
SHIFT = 4096
CELLS = ("lanes4x2k_p131072", "lanes4x2k_p1024000", "lanes4x1792s_p786432")


def _sides() -> list:
    v = os.environ.get("GH1_SIDES", "").strip() or "base:"
    out = []
    for part in [p for p in v.split(",") if p.strip()]:
        name, _, kv = part.partition(":")
        sets = [tuple(x.split("=", 1)) for x in kv.split("+") if "=" in x]
        for k, _ in sets:
            assert k in settings.table, f"GH1_SIDES: unknown setting {k}"
        out.append((name.strip(), sets))
    return out


def _side_ctx(sets: list) -> ExitStack:
    st = ExitStack()
    for k, val in sets:
        st.enter_context(_pc.switch(k, val))
    return st


class Tagger:
    """Tags every gather_hide region with its key and planned pieces (wraps Hide / Keys / Split methods)."""

    def __init__(self, monkeypatch):
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, owned_keys

        self.cur, self.tags, self.on = None, [], False
        gh = gather_hide
        orig_lr, orig_tails, orig_att = gh.Hide._long_region, gh.Hide.tails, gh.Hide.attention
        orig_lg, orig_kg, orig_region = gh.Hide._long_gathers, owned_keys.Keys.gathers, gh.Split.region
        me = self

        def long_region(self, key, steps, section):
            me.cur = {"key": str(key), "hist": [], "keys": [], "cover": round(self.cover.get(key, 0.0), 3)}
            try:
                return orig_lr(self, key, steps, section)
            finally:
                me.cur = None

        def tails(self, block, steps):
            me.cur = {"key": str(("tails", block.layer)), "hist": [], "keys": [], "cover": None}
            try:
                return orig_tails(self, block, steps)
            finally:
                me.cur = None

        def attention(self, i, steps, key=None):
            if me.cur is None and not self.long:
                me.cur = {"key": str(("attn", i) if key is None else key), "hist": [], "keys": [], "cover": None}
                try:
                    return orig_att(self, i, steps, key=key)
                finally:
                    me.cur = None
            return orig_att(self, i, steps, key=key)

        def long_gathers(self, key):
            plan = list(self.lplan.get(key, []))
            out = orig_lg(self, key)
            if me.cur is not None:
                for j, a, b in plan:
                    s = self.items[j][0]
                    owners = getattr(self.items[j][2], "owners", 1)
                    ms = gh.GATHER_FIXED_MS + int(owners) * (b - a) * self._rec / self._bw(j)
                    me.cur["hist"].append((int(s), int(j), int(a), int(b), round(ms, 3)))
            return out

        def key_gathers(self, key):
            plan = list(self.plan.get(key, []))
            out = orig_kg(self, key)
            if me.cur is not None:
                for (s, a, b), (_, _, ms) in zip(plan, out):
                    me.cur["keys"].append((int(s), int(a), int(b), round(ms, 3)))
            return out

        def region(self, gathers, steps, section, after_last=False, cover=None, own=None):
            if me.on:
                t = dict(me.cur) if me.cur is not None else {"key": "?", "hist": [], "keys": [], "cover": None}
                t["n_gathers"], t["n_steps"] = len(gathers), len(steps)
                t["est"] = round(sum(g[2] for g in gathers if len(g) > 2), 3) if cover is not None else None
                t["region_cover"] = None if cover is None else round(cover, 3)
                me.tags.append(t)
            return orig_region(self, gathers, steps, section, after_last=after_last, cover=cover, own=own)

        monkeypatch.setattr(gh.Hide, "_long_region", long_region)
        monkeypatch.setattr(gh.Hide, "tails", tails)
        monkeypatch.setattr(gh.Hide, "attention", attention)
        monkeypatch.setattr(gh.Hide, "_long_gathers", long_gathers)
        monkeypatch.setattr(owned_keys.Keys, "gathers", key_gathers)
        monkeypatch.setattr(gh.Split, "region", region)


def _per_region(log: list, clocks: list, ghz: float) -> list:
    """[(compute ms per chip, stalls per chip, past per chip)] a region (test_packed_walls._region_exposed's rule)."""
    ms = lambda t, a, b: max(0, int(t[b]) - int(t[a])) / ghz / 1e6  # noqa: E731
    out = []
    for reg in log:
        start = next(v for k, _, v in reg if k == "start")
        endc = next(v for k, _, v in reg if k == "end_compute")
        endg = next(v for k, _, v in reg if k == "end_gather")
        stalls, before = [0.0] * len(clocks), None
        for k, _, v in reg:
            if k == "before":
                before = v
            elif k == "after":
                for c, t in enumerate(clocks):
                    stalls[c] += ms(t, before, v)
        comp = [ms(t, start, endc) for t in clocks]
        past = [ms(t, endc, endg) for t in clocks]
        out.append((comp, stalls, past))
    return out


def _run(cell, prev: bool, stamped: bool):
    """One chunk of ``cell`` (test_section_jitter.PackedCell's chunk without the profiler); returns (wall ms, regions)."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    model, n, lens = cell.runtime.model, len(cell.lens), cell.lens
    order = [(k + cell.it) % n for k in range(n)]
    segs, ids, sts = [], [], []
    for k in order:
        s = cell.h - (lens[k] if prev else 0)
        segs.append(Segment(k, s, s + lens[k], None))
        ids.append(cell.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
        sts.append(cell.states[k])
    desc = cell.make(segs)
    inp = PD.make_input(cell.mesh, desc, ids)
    model.sync()
    st = None
    if stamped:
        st = gather_hide.stamps(cell.mesh)
        if cell.ghz is None:
            from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz

            gather_hide.warm_stamps(cell.mesh)
            cell.ghz = _ghz(cell.mesh, st)
        gather_hide.LOG.clear()
        history_gather.TRACE = []
    t0 = time.time()
    try:
        nat = PD.ids_from_input(cell.mesh, inp, desc)
        PD.run_chunk(model, desc, nat, sts, cell.layers, last=False, inp=inp)
        model.sync()
        wall = (time.time() - t0) * 1e3
        regs = None
        if stamped:
            log = list(gather_hide.LOG)
            regs = _per_region(log, st.read(), cell.ghz) if (st is not None and log) else []
    finally:
        history_gather.TRACE = None
        ttnn.deallocate(inp)
    if not prev:
        cell.it += 1
    return wall, regs


def _cell_sides(cell, mesh, name: str, sides: list, n: int, n_st: int, tagger) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

    res = {}
    for sname, sets in sides:  # (every side warm: its programs built before any timed round)
        with _side_ctx(sets):

            def one():
                _run(cell, True, False)
                return round(_run(cell, False, False)[0], 1)

            w = warm_up(mesh, one)
            assert w["warm"], f"{name} {sname}: not warm"
            _run(cell, True, False)
            _run(cell, False, True)  # (the stamps' programs once)
        res[sname] = {"walls": [], "stamped": [], "plan": None, "builds": 0}
    e0 = cache_entries(mesh)
    for r in range(n):
        for sname, sets in sides:
            with _side_ctx(sets):
                _run(cell, True, False)
                res[sname]["walls"].append(round(_run(cell, False, False)[0], 2))
    for r in range(n_st):
        for sname, sets in sides:
            with _side_ctx(sets):
                _run(cell, True, False)
                tagger.tags.clear()
                tagger.on = True
                try:
                    wall, regs = _run(cell, False, True)
                finally:
                    tagger.on = False
                tags = list(tagger.tags)
                if res[sname]["plan"] is None:
                    res[sname]["plan"] = json.loads(json.dumps(gather_hide.LAST_PLAN, default=str))
                rows = []
                for k, (comp, stalls, past) in enumerate(regs or []):
                    t = tags[k] if k < len(tags) else {"key": "?"}
                    exp = [a + b for a, b in zip(stalls, past)]
                    w = max(range(len(exp)), key=lambda c: exp[c]) if exp else 0
                    rows.append(
                        dict(
                            t,
                            comp_w=round(comp[w], 3) if comp else 0.0,
                            comp_med=round(statistics.median(comp), 3) if comp else 0.0,
                            stall_w=round(stalls[w], 3) if stalls else 0.0,
                            past_w=round(past[w], 3) if past else 0.0,
                            exp_w=round(exp[w], 3) if exp else 0.0,
                            exp_chip=w,
                            exp_med=round(statistics.median(exp), 3) if exp else 0.0,
                        )
                    )
                chips = len(regs[0][0]) if regs else 0
                per_chip = [sum(c_[1][c] + c_[2][c] for c_ in regs) for c in range(chips)] if regs else [0.0]
                res[sname]["stamped"].append(
                    {
                        "wall": round(wall, 2),
                        "regions": rows,
                        "exp_worst": round(max(per_chip), 3),
                        "exp_least": round(min(per_chip), 3),
                        "comp_sum_w": round(sum(r_["comp_w"] for r_ in rows), 3),
                    }
                )
    e1 = cache_entries(mesh)
    for sname in res:
        res[sname]["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    return res


def _report(name: str, res: dict) -> str:
    lines = [f"## {name}", ""]
    base = None
    for sname, d in res.items():
        wm = statistics.median(d["walls"]) if d["walls"] else 0.0
        ew = statistics.median([s["exp_worst"] for s in d["stamped"]]) if d["stamped"] else 0.0
        el = statistics.median([s["exp_least"] for s in d["stamped"]]) if d["stamped"] else 0.0
        cs = statistics.median([s["comp_sum_w"] for s in d["stamped"]]) if d["stamped"] else 0.0
        if base is None:
            base = wm
        lines.append(
            f"- side {sname}: wall median {wm:.2f} ms ({wm - base:+.2f} vs first side; n {len(d['walls'])}, p10-p90 "
            f"{_q(d['walls'], 0.1):.1f}-{_q(d['walls'], 0.9):.1f}); exposed gathers (stamps, n {len(d['stamped'])}) "
            f"worst chip {ew:.3f}, least chip {el:.3f} ms; regions' compute span sum {cs:.2f} ms; program builds "
            f"during the rounds {d['builds']}"
        )
    for sname, d in res.items():
        if not d["stamped"]:
            continue
        lines += [
            "",
            f"### {name} side {sname}: per region (median over {len(d['stamped'])} stamped runs; worst chip)",
            "",
            f"plan: {d['plan']}",
            "",
            "| # | region | history pieces (src, item, a..b, est ms) | key pieces (src, a..b, est ms) | cover | est | "
            "compute | stalls | past | exposed (worst / median chip) | worst chips |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        nreg = max(len(s["regions"]) for s in d["stamped"])
        for k in range(nreg):
            rr = [s["regions"][k] for s in d["stamped"] if k < len(s["regions"])]
            r0 = rr[0]
            med = lambda f: statistics.median([x[f] for x in rr])  # noqa: E731
            chips = defaultdict(int)
            for x in rr:
                chips[x["exp_chip"]] += 1
            hist = "; ".join(f"L{s} i{j} {a}..{b} {ms}" for s, j, a, b, ms in r0.get("hist", []))
            keys = "; ".join(f"L{s} {a}..{b} {ms}" for s, a, b, ms in r0.get("keys", []))
            lines.append(
                f"| {k} | {r0['key']} | {hist} | {keys} | {r0.get('region_cover')} | {r0.get('est')} | "
                f"{med('comp_w'):.3f} | {med('stall_w'):.3f} | {med('past_w'):.3f} | {med('exp_w'):.3f} / "
                f"{med('exp_med'):.3f} | {dict(sorted(chips.items(), key=lambda x: -x[1])[:3])} |"
            )
    return "\n".join(lines)


def _q(xs: list, q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@mesh_parametrize(timeout_s=2 * 3600)
def test_gh1_gather_plan(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "GH.1 measures DECODER_SKIP=decode"
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP

    SJ = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_section_jitter")
    try:  # (the resident runner keeps helper modules of an earlier request: take this tree's)
        SJ = importlib.reload(SJ)
    except ImportError:
        pass
    v = os.environ.get("GH1_CELLS", "").strip()
    cells = [c for c in v.split(",") if c.strip()] if v else list(CELLS)
    sides = _sides()
    n, n_st = int(os.environ.get("GH1_N", "12") or 12), int(os.environ.get("GH1_STAMPED", "6") or 6)
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // CHUNK) * CHUNK
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nslots = max(len(SJ.LENS[c.rsplit("_p", 1)[0]]) for c in cells)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nslots))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    pos = [int(c.rsplit("_p", 1)[1]) for c in cells]
    text = PositionGolden(S, (nslots - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    tagger = Tagger(monkeypatch)
    print(f"GH1 cells {cells}, sides {sides}, N {n}, stamped {n_st}", flush=True)
    raw, out = {}, []
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    t0 = time.time()
    try:
        for c in cells:
            case, h = c.rsplit("_p", 1)
            cell = SJ.PackedCell(runtime, kv, mesh_device, layers, case, int(h), text)
            with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                res = _cell_sides(cell, mesh_device, c, sides, n, n_st, tagger)
            raw[c] = res
            rep = _report(c, res)
            out.append(rep)
            print(rep, flush=True)
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        path = os.environ.get("GH1_RAW", "").strip() or "/tmp/gh1_gather_plan.json"
        try:
            with open(path, "w") as f:
                json.dump(raw, f, default=str)
            print(f"GH1 raw -> {path}", flush=True)
        except OSError as e:
            print(f"GH1 raw not written ({path}): {e}", flush=True)
    print("\n\n".join(out) + f"\nGH1 total {time.time() - t0:.0f} s", flush=True)

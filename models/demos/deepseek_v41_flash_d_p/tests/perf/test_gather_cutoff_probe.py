# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CP.1 (OWNER 2026-12-15): the packed history-transfer plans' cutoffs, measured per packing against the SUM of the
chunk's histories. Measurement only: no model code or default changes.

CP.3 (OWNER 2026-12-15) deleted PB.6L long hiding (PACKED_LONG_HIDE, gather_hide.Hide._long_items / _long_plan):
the plans ``long`` and ``wide`` and test_cutoff_bands (its estimate's CPU bands) below are gone; CP.1's / CP.2's
records of them stay in results/CP.1_report.md / CP.2_report.md. The plans now: basic, engine (forced, as below) and
CP.3's unforced rule sides ``rule`` (GATHER_ENGINE_RULE=count: the shipped tt/gather_engine.pick) and ``longest``
(GATHER_ENGINE_RULE=longest: the longest history alone); a ``rule`` / ``longest`` chunk must take the plan
gather_engine.pick gives on the cell's histories (CP3_CELLS / CP_PLANS=basic,rule,longest: CP.3's probe).

A packed chunk's history transfers (tt/gather_hide.Hide) run one of three plans:
    basic   PB.3H / GH.1: whole items beside the attention phases (PACKED_LONG_HIDE=off, the engine off)
    long    PB.6L: pieces over every cover region (PACKED_LONG_HIDE=on and ``Hide._long_items``: an item's estimated
            gather outlasts one attention phase's cover), the engine off
    engine  GE.1 / GZ.1: the gather engine (PACKED_GATHER_ENGINE=on and the LONGEST segment history >=
            GATHER_ENGINE_MIN_HIST, 393216)

test_gather_cutoff_probe (one model load, BATCH_SHARED: layers 0-20 under DECODER_SKIP=decode; the gate's packed env).
Cells (CP_CELLS, ``<case>|<history>``; CP.1's: CP1_CELLS, 4x2k at 262144 / 524288 and 8x1k at 131072 / 262144):
test_section_jitter.PackedCell's ladder chunk (ChunkDescriptor.packed for 4x2k, GluedChunk else; segment k in slot k
reading the text from k x 4096; PACKED=on, PACKED_GLUED=on). Per cell, kind (CP_KINDS: steady; resumed =
write_start start + 128) and plan (CP_PLANS, default basic,long,engine), switched IN-PROCESS per chunk:
    basic   PACKED_LONG_HIDE=off, gather_engine.force(False)
    long    PACKED_LONG_HIDE=on, gather_engine.force(False), Hide._long_items -> True (forced: the plan whatever the
            items' length, as tests/packed/test_long_paths_consistency.py's fl side)
    engine  PACKED_LONG_HIDE=on (as served), GATHER_ENGINE_ALWAYS=on (the engine whatever the history)
    wide    (diagnostic, not in the default) PACKED_LONG_HIDE=on, the engine off, Hide._long_items -> False: the basic
            plan with PB.6L's other effect (index-key decodes >= DECODE_WIDE_ROWS on the whole grid, DS41-336)
Every timed chunk asserts the plan its Hide actually took (wrapped Hide.__init__: engine / long / basic), else fails.
Fresh traffic (rule 20 c, as the ladder): every timed chunk's previous chunk runs untimed first; the segments' order
(lane -> slot) rotates every chunk; the position moves by CP_OFFS (0 / 512 / 1024 / 1536 tokens) chunk by chunk.
Per cell, kind and plan: each plan warmed (testing/profile.warm_up), then CP_N rounds of every plan once in a seeded
random order (median wall, p10-p90, paired difference vs basic a round), then CP_STAMPED stamped chunks a plan
(gather_hide device clock stamps, test_gather_engine_ab._run's rule: region stalls + the last gather past the compute
+ the serial sends at the deadlines, worst chip; median): the exposed gathers. Program builds during the timed and
stamped chunks are counted (cp_program_builds).
Recorded (no text tag): cp_<case>_p<h>_<plan>_{steady,resumed}_ms (median wall), cp_<case>_p<h>_<plan>_exposed_ms
(steady, stamped), cp_<case>_p<h>_<plan>_exposed_resumed_ms, ..._{steady,resumed}_spread_ms (p90 - p10),
cp_program_builds. Outputs are byte-identical across plans by construction (test_long_paths_consistency covers it):
no accuracy check here. Writes CP_OUT (json; default /scratch/$USER/cp1/probe.json).

    BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_cutoff_probe.py

CP.2 (OWNER 2026-12-15, overseer OV-146 / OV-147; the default now: the sweep). Which quantity of a packed chunk's
histories (the longest, the sum, the count of long ones, or a combination) decides basic vs the engine. Cells (CELLS,
run in the order A, C, B; CP_CELLS overrides):
    A  equal histories, h in H_A (65536 .. 1024000): 4x2k, 8x1k, 1x8k (one 8192 segment on the packed path: a lone
       segment runs the single path's steps with no gather_hide.Hide, DS41-484: its plans are asserted "none") and
       single (one served 8192 request, PACKED=off: basic = SINGLE_GATHER_ENGINE's serial prefetch (single_gather.
       force(False)), engine = GATHER_ENGINE_ALWAYS=on: SINGLE_GATHER_ENGINE's engine, asserted from single_gather.STATS)
    C  count of long histories at a fixed longest, h in H_C: ``<case>_n<k>|<h>`` = k segments at h, the rest at 8192
       (4x2k k = 1, 2; 8x1k k = 1, 2, 4; k = all is A's cell)
    B  mixed: ``<case>_n1|1024000`` (the others at 8192), ``<case>_o<r>|<h>`` (segment 0 at h, the others at r:
       o262144|1024000, o65536|524288), ``<case>_agentx|548864`` (MIXED: 61k / 139k / 308k / 547k; 8x1k the same twice)
Plans: basic and engine; long hiding as a control at LONG_CONTROL (A) / LONG_CONTROL_C (C). Per cell and kind (steady,
resumed): every plan warmed, CP_N (16) rounds in seeded random plan order (CP.1's fresh traffic), and when an engine /
long paired margin is within 1x its IQR after them, CP_N more (once); then CP_STAMPED stamped chunks a plan (packed
multi-segment cells: the exposed gathers); program builds over the rounds and stamps must be 0; then one profiled chunk
a plan (after one discarded: GEA._run's prof mode / _run_single's: the compute's device ms, slowest chip). Reuse
(OV-147): the cells already in CP_OUT (attempt 1: 4x2k / 4x1792s / 8x1k equal histories and its three MIXED cells) are
not re-measured: only a plan they lack (long at 196608 / 262144: paired against a control basic, ``basic_ctl``) and
their device ms. Recorded (no text tag): cp2_<tag>_h<h>_<plan>_{steady,resumed}_ms, ..._exposed{,_resumed}_ms,
..._device{,_resumed}_ms, ..._{steady,resumed}_spread_ms, ..._{steady,resumed}_vs_basic_ms /
..._{steady,resumed}_slower_rounds (non-basic plans), ..._{steady,resumed}_rounds; cp_program_builds. The JSON (CP_OUT,
default /scratch/$USER/cp2/probe.json, written after every cell) carries every round, ``crossover`` (per packing) and
``fit`` (which quantity predicts the winner over every packed multi-segment cell, with its misclassified cells).
The CP.2 sweep is CP_MODE=cp2 (CP.1's / CP.3's runs: CP_MODE=cp2 with their CP_CELLS / CP_PLANS).

AB.2 (OWNER 2026-12-15; the default now, CP_MODE=ab2): a paired, interleaved A/B of CP.3's shipped rule against the old
one, both unforced and switched in-process per chunk: ``rule`` (GATHER_ENGINE_RULE=count: longest >= 393216 OR >= 4
segments >= 229376) vs ``longest`` (GATHER_ENGINE_RULE=longest: longest >= 393216 only); every cutoff at its shipped
default (asserted). Cells (AB2_CELLS): where the two rules choose differently, 4x2k / 4x1792s / 8x1k at 229376, 262144,
327680 (equal histories), 8x1k_n4|262144 and 8x1k_n8|262144 (k at 262144, the rest at 8192; n8 is the equal-history
chunk again, built through the mixed-cell path: a replicate); controls where they agree: 4x2k|131072 (both basic,
first) and 4x2k|1024000 (both engine, last). Per cell and kind (steady, resumed): both sides warmed, exactly CP_N (16)
rounds of both in seeded random order (CP.1's fresh traffic; no extra rounds), CP_STAMPED stamped chunks a side (the
exposed gathers), 0 program builds asserted, the plan each timed chunk took asserted (gather_engine.pick on the
cell's histories under that side's rule), one profiled chunk a side (after one discarded: the device ms, slowest
chip). Recorded: ab2_<tag>_h<h>_<side>_{steady,resumed}_ms (median wall), ..._device{,_resumed}_ms,
..._exposed{,_resumed}_ms, ..._{steady,resumed}_spread_ms; ab2_<tag>_h<h>_{steady,resumed}_rule_minus_longest_ms (the
paired median, can be < 0), ..._rule_minus_longest_slower_rounds; cp_program_builds. JSON: CP_OUT (default
/scratch/$USER/ab2/probe.json) with every round and ``ab2`` (per cell: paired median, IQR, rounds slower, sign test,
verdict win / tie / loss).
"""

from __future__ import annotations

import importlib
import json
import os
import random
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request: take this tree's)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("CP_MODE", "CP_CELLS", "CP_PLANS", "CP_KINDS", "CP_N", "CP_STAMPED", "CP_OUT", "CP_SEED", "CP_OFFS")
BATCH_LAYERS = "executed"
CP1_CELLS = ("4x2k|262144", "4x2k|524288", "8x1k|131072", "8x1k|262144")  # (CP.1's cells: CP_CELLS=<these>)
SWEEP_H = (131072, 163840, 196608, 229376, 262144, 327680)  # (attempt 1's equal-history sweep: its records are reused)
REST = 8192  # (OV-146 C / B: the short requests' history)
AGENTX = (61440, 139264, 307200, 548864)  # (OV-146 B: an AgentX-like spread, 61k / 139k / 308k / 547k)
# one request's history per segment k (segment id order); the cell's h is the longest. The first three: attempt 1's
MIXED = {
    "4x2k_1long": ("4x2k", (524288, 8192, 8192, 8192)),
    "8x1k_1long": ("8x1k", (262144,) + (32768,) * 7),
    "4x2k_stair": ("4x2k", (262144, 131072, 65536, 16384)),
    "4x2k_agentx": ("4x2k", AGENTX),
    "8x1k_agentx": ("8x1k", AGENTX * 2),
}
H_A = (65536, 131072, 196608, 262144, 393216, 524288, 786432, 1024000)  # OV-146 A
H_C = (196608, 262144, 524288)  # OV-146 C
CELLS_A = tuple(f"{c}|{h}" for c in ("4x2k", "8x1k", "1x8k", "single") for h in H_A)
CELLS_C = tuple(f"{c}_n{k}|{h}" for h in H_C for c, ks in (("4x2k", (1, 2)), ("8x1k", (1, 2, 4))) for k in ks)
CELLS_B = tuple(
    x
    for c in ("4x2k", "8x1k")
    for x in (f"{c}_n1|1024000", f"{c}_o262144|1024000", f"{c}_agentx|{max(AGENTX)}", f"{c}_o65536|524288")
)
CELLS = CELLS_A + CELLS_C + CELLS_B
PLANS = ("basic", "engine")
# AB.2 (CP_MODE=ab2, the default): CP.3's rule vs the old one where they choose differently, plus two controls
AB2_BAND = tuple(f"{c}|{h}" for c in ("4x2k", "4x1792s", "8x1k") for h in (229376, 262144, 327680))
AB2_CELLS = ("4x2k|131072",) + AB2_BAND + ("8x1k_n4|262144", "8x1k_n8|262144", "4x2k|1024000")
AB2_PLANS = ("longest", "rule")  # (the base, then the shipped rule: diffs are rule - longest)
# the shipped cutoffs AB.2 measures at (tt/settings.py defaults; asserted at run time)
AB2_DEFAULTS = {
    "GATHER_ENGINE_MIN_HIST": 393216,
    "GATHER_ENGINE_LONG_HIST": 229376,
    "GATHER_ENGINE_LONG_COUNT": 4,
}


def mode() -> str:
    """CP_MODE: ab2 (AB.2's paired rule A/B, the default) or cp2 (CP.2's sweep; CP.1 / CP.3 with their CP_CELLS)."""
    m = os.environ.get("CP_MODE", "").strip() or "ab2"
    assert m in ("ab2", "cp2"), f"CP_MODE={m}: ab2 or cp2"
    return m


def base_plan() -> str:
    """The plan the paired differences are taken against: longest (ab2) / basic (cp2)."""
    return "longest" if mode() == "ab2" else "basic"


# CP.3's probe (CP_PLANS=basic,rule,longest; CP3_CELLS): the band CP.3 moves, on the chunk shapes of the gate's walls
CP3_CELLS = ("4x2k|262144", "8x1k|262144", "4x2k_n1|262144")
SHIFT = 4096  # (test_packed_walls.SHIFT: segment k reads the text from k x SHIFT)
OFFS = (0, 512, 1024, 1536)  # fresh positions: the chunk's history moves by these, chunk by chunk
SEGS = {"4x2k": (2048,) * 4, "4x1792s": (1792, 1792, 1792, 1792, 1024), "8x1k": (1024,) * 8}
# + the one-segment paths: 1x8k (packed, a lone segment: PackedChunk.trivial) and single (one served request, PACKED=off)
ALL_SEGS = {**SEGS, "1x8k": (8192,), "single": (8192,)}
JITTER_CASE = {"4x2k": "lanes4x2k", "4x1792s": "lanes4x1792s", "8x1k": "lanes8x1k"}  # (test_section_jitter.LENS)
# the compressed KV sources' compress ratio (checkpoint config.json text_config.compress_ratios: 2 at layers 2 / 8 / 14,
# the sources whose history a decode-skip chunk gathers; layer 20's readers are decoder layers): the device run checks
# it against the items' own ckv.ratio (printed per cell)
SOURCE_RATIO = 2
BOXES = {"quietbox_2x2": (2, 2), "loudbox_2x4": (2, 4), "galaxy_4x4": (4, 4), "galaxy_8x4": (8, 4)}


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


def _knob(name: str, default):
    v = os.environ.get(name, "").strip()
    return type(default)(v) if v else default


def _med(xs):
    return round(statistics.median(xs), 3) if xs else 0.0


def _q(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _record(name: str, value) -> None:
    """The gate's glob (cp_*_steady_ms) has no trailing *: record without F276's text tag (DS41-577)."""
    tok = os.environ.pop("BRINGUP_POS_TOKENS", None)
    try:
        metrics.record(name, value)
    finally:
        if tok is not None:
            os.environ["BRINGUP_POS_TOKENS"] = tok


def _out_path() -> str:
    return os.environ.get("CP_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/{mode()}/probe.json"


# ------------------------------------------------------------------------------------- CP.2: cells, plans, analysis
def parse_cell(name: str) -> tuple[str, str, tuple[int, ...] | None, int]:
    """``name`` -> (tag, packing, per-segment histories or None (every segment at h), h = the longest)."""
    head, h = name.split("|")
    if head in MIXED:
        case, hs = MIXED[head]
        assert int(h) == max(hs), f"{name}: the cell's h is its longest history {max(hs)}"
        return head, case, tuple(hs), max(hs)
    if "/" in h:
        hs = tuple(int(x) for x in h.split("/"))
        assert len(hs) == len(SEGS[head]), (name, len(SEGS[head]))
        return f"{head}_mix", head, hs, max(hs)
    if "_" in head:  # <case>_n<k> (k at h, the rest at REST) / <case>_o<r> (segment 0 at h, the rest at r)
        case, spec_ = head.split("_", 1)
        n, hh = len(SEGS[case]), int(h)
        if spec_[0] == "n":
            k = int(spec_[1:])
            assert 1 <= k <= n, name
            return head, case, (hh,) * k + (REST,) * (n - k), hh
        assert spec_[0] == "o", f"unknown cell {name}"
        r = int(spec_[1:])
        assert r <= hh, name
        return head, case, (hh,) + (r,) * (n - 1), hh
    assert head in ALL_SEGS, f"unknown packing {head} ({sorted(ALL_SEGS)} or {sorted(MIXED)})"
    return head, head, None, int(h)


def histories(name: str) -> tuple[int, ...]:
    """Every segment's history of a cell (equal-history cells: h a segment)."""
    _, case, hs, h = parse_cell(name)
    return tuple(hs) if hs is not None else (h,) * len(ALL_SEGS[case])


def cell_plans(name: str) -> list[str]:
    """The plans a cell runs (CP_PLANS overrides): basic and engine (cp2) / longest and rule (ab2)."""
    dflt = AB2_PLANS if mode() == "ab2" else PLANS
    if os.environ.get("CP_PLANS", "").strip():
        return _env_list("CP_PLANS", dflt)
    return list(dflt)


RULE_PLANS = {"rule": "count", "longest": "longest"}  # CP.3: GATHER_ENGINE_RULE of the unforced sides


def want_plan(case: str, plan: str, hs=None) -> str:
    """The plan a timed chunk must report: packed multi-segment chunks: gather_hide.Hide's (basic / engine; CP.3's
    ``rule`` / ``longest``: what gather_engine.pick gives on the cell's histories ``hs`` under that GATHER_ENGINE_RULE,
    read inside the plan's switch); 1x8k: none (a lone segment runs no Hide, DS41-484); single: serial (P.75's
    prefetch) / engine (single_gather)."""
    if case == "1x8k":
        return "none"
    if plan in RULE_PLANS:
        from models.demos.deepseek_v41_flash_d_p.tt import gather_engine as GE

        if case == "single":
            return "engine" if GE.pick(hs, int(GE.settings.get("SINGLE_GATHER_ENGINE_MIN_HIST"))) else "serial"
        return "engine" if GE.use(hs) else "basic"
    if case == "single":
        return {"basic": "serial", "engine": "engine"}[plan]
    return {"basic": "basic", "engine": "engine"}[plan]


def _iqr(xs) -> float:
    return round(_q(xs, 0.75) - _q(xs, 0.25), 3) if xs else 0.0


def verdict(rs: dict, rr: dict, plan: str = "engine") -> str:
    """``plan`` vs basic over both kinds: win = the paired median < 0 in both with at most rounds / 4 rounds slower (the
    brief's rule); loss = the paired median > 0 in both; else tie."""
    ds = [r[plan] for r in (rs, rr) if r is not None and plan in r and r[plan].get("diff_vs_basic") is not None]
    if len(ds) < 2:
        return "n/a"
    if all(d["diff_vs_basic"] < 0 and d["slower_than_basic"] <= d.get("rounds", len(d["walls"])) // 4 for d in ds):
        return "win"
    if all(d["diff_vs_basic"] > 0 for d in ds):
        return "loss"
    return "tie"


def _cell_rows(report: dict) -> dict:
    out = {}
    for name in sorted({k.rsplit("|", 1)[0] for k in report if isinstance(k, str) and k.count("|") == 2}):
        try:
            tag, case, hs, h = parse_cell(name)
        except (AssertionError, KeyError, ValueError):
            continue
        out[name] = (case, histories(name), report.get(f"{name}|steady"), report.get(f"{name}|resumed"))
    return out


def crossover(report: dict) -> dict:
    """Per packing (equal histories), the first h where the engine wins (``verdict``) and whether every larger h keeps
    it; every cell's verdict."""
    out, cells = {}, {}
    for name, (case, hs, rs, rr) in _cell_rows(report).items():
        if rs is None or rr is None or "engine" not in rs or "basic" not in rs:
            continue
        v = dict(
            histories=list(hs),
            engine=verdict(rs, rr),
            steady=(rs["engine"]["diff_vs_basic"], rs["engine"]["slower_than_basic"], rs["engine"].get("rounds")),
            resumed=(rr["engine"]["diff_vs_basic"], rr["engine"]["slower_than_basic"], rr["engine"].get("rounds")),
            device=(rs["basic"].get("device"), rs["engine"].get("device")),
        )
        cells[name] = v
        if len(set(hs)) == 1:
            out.setdefault(case, []).append(dict(v, h=hs[0]))
    res = {"rule": "engine paired median < 0 in steady and resumed, <= rounds / 4 rounds slower", "cells": cells}
    for case, rows in out.items():
        rows.sort(key=lambda v: v["h"])
        first = next((v["h"] for v in rows if v["engine"] == "win"), None)
        res[case] = dict(
            crossover=first,
            stays=None if first is None else all(v["engine"] == "win" for v in rows if v["h"] >= first),
            verdicts=[(v["h"], v["engine"]) for v in rows],
        )
    return res


def fit(report: dict, long_at=(131072, 196608, 262144, 393216)) -> dict:
    """Over every packed multi-segment cell (4x2k, 4x1792s, 8x1k; equal and mixed histories): which quantity predicts
    the engine's win (``verdict`` == win) with a rule 'engine iff q >= t': the longest history, the sum, the count of
    histories >= L (each L of ``long_at``), and longest >= a OR sum >= b. Per quantity the best threshold(s) and the
    misclassified cells; also against 'engine faster' (paired median < 0 in both kinds)."""
    pts = []
    for name, (case, hs, rs, rr) in _cell_rows(report).items():
        if case not in SEGS or rs is None or rr is None or "engine" not in rs or "basic" not in rs:
            continue
        v = verdict(rs, rr)
        faster = all(r["engine"]["diff_vs_basic"] < 0 for r in (rs, rr))
        pts.append((name, hs, v == "win", faster))
    q = {"longest": lambda hs: max(hs), "sum": lambda hs: sum(hs)}
    for L in long_at:
        q[f"count>={L}"] = lambda hs, L=L: sum(x >= L for x in hs)
    res = {"cells": len(pts)}
    for lab, j in (("win", 2), ("faster", 3)):
        rows = {}
        for qn, f in q.items():
            vals = sorted({f(p[1]) for p in pts})
            best = None
            for t in vals + [vals[-1] + 1 if vals else 1]:
                mis = [p[0] for p in pts if (f(p[1]) >= t) != p[j]]
                if best is None or len(mis) < len(best[1]):
                    best = (t, mis)
            rows[qn] = dict(threshold=best[0], errors=len(best[1]), misclassified=best[1]) if best else None
        lv, sv = sorted({max(p[1]) for p in pts}), sorted({sum(p[1]) for p in pts})
        best = None
        for a in lv + [lv[-1] + 1]:
            for b in sv + [sv[-1] + 1]:
                mis = [p[0] for p in pts if (max(p[1]) >= a or sum(p[1]) >= b) != p[j]]
                if best is None or len(mis) < len(best[2]):
                    best = (a, b, mis)
        rows["longest>=a or sum>=b"] = dict(threshold=best[:2], errors=len(best[2]), misclassified=best[2])
        res[lab] = rows
    res["points"] = [(p[0], list(p[1]), p[2], p[3]) for p in pts]
    return res


def _sign_p(k: int, n: int) -> float:
    """Two-sided sign test: P(|#slower - n/2| >= |k - n/2|) under no effect (ties already excluded from n)."""
    from math import comb

    if n <= 0:
        return 1.0
    d = abs(k - n / 2)
    return round(min(1.0, sum(comb(n, i) for i in range(n + 1) if abs(i - n / 2) >= d) / 2**n), 4)


def ab2_verdict(rows) -> str:
    """AB.2's verdict on the paired differences rule - longest over both kinds (``rows``: the rule rows): win = the
    paired median < 0 in both kinds with at most rounds / 4 rounds slower; loss = > 0 in both with at most rounds / 4
    rounds faster; else tie."""
    ds = [r for r in rows if r is not None and r.get("diff_vs_longest") is not None]
    if len(ds) < 2:
        return "n/a"

    def q(d):
        return d.get("rounds", len(d["diffs"])) // 4

    if all(d["diff_vs_longest"] < 0 and d["slower_than_longest"] <= q(d) for d in ds):
        return "win"
    if all(d["diff_vs_longest"] > 0 and sum(x < 0 for x in d["diffs"]) <= q(d) for d in ds):
        return "loss"
    return "tie"


def ab2_summary(report: dict) -> dict:
    """Per AB.2 cell: what each rule chose, the paired median (rule - longest), its IQR, rounds slower / faster, the
    sign test's p, both sides' walls and device ms per kind, and the verdict."""
    out = {}
    for name in AB2_CELLS:
        rs, rr = report.get(f"{name}|steady"), report.get(f"{name}|resumed")
        if not rs or "rule" not in rs:
            continue
        cell = dict(histories=list(histories(name)))
        for kind, r in (("steady", rs), ("resumed", rr)):
            if not r or "rule" not in r or "longest" not in r:
                continue
            ru, lo = r["rule"], r["longest"]
            ds = ru.get("diffs", [])
            nz = [d for d in ds if d != 0]
            cell[kind] = dict(
                plans=dict(rule=ru.get("plan"), longest=lo.get("plan")),
                diff_ms=ru.get("diff_vs_longest"),
                iqr_ms=ru.get("diff_iqr"),
                slower=ru.get("slower_than_longest"),
                faster=sum(d < 0 for d in ds),
                rounds=ru.get("rounds"),
                sign_p=_sign_p(sum(d > 0 for d in nz), len(nz)),
                wall=dict(rule=ru.get("wall"), longest=lo.get("wall")),
                host=dict(rule=ru.get("host"), longest=lo.get("host")),
                exposed=dict(rule=ru.get("exposed"), longest=lo.get("exposed")),
                device=dict(rule=ru.get("device"), longest=lo.get("device")),
            )
        cell["verdict"] = ab2_verdict([(rs or {}).get("rule"), (rr or {}).get("rule")])
        out[name] = cell
    return out


def _mix_cell(SJ, runtime, kv, mesh_device, layers, case: str, hs, text):
    """test_section_jitter.PackedCell with one history per segment: the chunk's segment k starts at hs[k] (+ the fresh
    offset); GEA._run builds the segments at the cell's h (the longest), and ``make`` moves each by hs[k] - h."""
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    h = max(hs)
    cell = SJ.PackedCell(runtime, kv, mesh_device, layers, JITTER_CASE[case], h, text)
    base = cell.make

    def make(segs):
        out = []
        for sg in segs:
            d = int(hs[sg.slot]) - h
            out.append(
                Segment(sg.slot, sg.start + d, sg.end + d, None if sg.write_start is None else sg.write_start + d)
            )
        return base(out)

    cell.make = make
    return cell


def _one8k_cell(SJ, runtime, kv, mesh_device, layers, h, text):
    """1x8k: one 8192-token segment in slot 0 on the packed path (GluedChunk, as the ladder's 1x8k rung)."""
    cell = SJ.PackedCell(runtime, kv, mesh_device, layers, "lanes8x1k", h, text)
    cell.lens = (CHUNK,)
    cell.states = cell.states[:1]
    return cell


class SingleCell:
    """One served 8192 request through PACKED=off (test_wd1_chunk_time's single: ChunkDescriptor.single, host ids,
    slot 0's serving state); resumed = write_start start + 128."""

    def __init__(self, runtime, kv, mesh, layers, h, text):
        self.runtime, self.mesh, self.layers, self.h, self.text = runtime, mesh, layers, h, text
        self.lens = (CHUNK,)
        self.states = [runtime.state(kv, 0)]
        self.resumed, self.it, self.ghz = False, 0, None


def _run_single(cell, prev: bool, mode: str = "wall", **_kw) -> dict:
    """One chunk of a SingleCell (modes wall / prof: GEA._run's)."""
    from models.demos.deepseek_v41_flash_d_p.tests.perf.test_gather_engine_ab import SEND_SECTIONS
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor

    assert mode in ("wall", "prof"), mode
    model = cell.runtime.model
    s = cell.h - (CHUNK if prev else 0)
    w = s + 128 if (cell.resumed and not prev) else None
    desc = ChunkDescriptor.single(CHUNK, 0, s, s + CHUNK, w)
    ids = cell.text[s : s + CHUNK].long()
    model.sync()
    if mode == "prof":
        profiler.enable(cell.mesh, rt=True)
        profiler.set_layer(None)
        profiler.signpost("pre")
    out = {}
    t0 = time.time()
    try:
        PD.run_chunk(model, desc, ids, cell.states, cell.layers, last=False)
        out["host"] = (time.time() - t0) * 1e3
        model.sync()
        out["wall"] = (time.time() - t0) * 1e3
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
    finally:
        if mode == "prof":
            profiler.disable()
    if not prev:
        cell.it += 1
    return out


def _load_prior(path: str) -> dict:
    """OV-147: the cells already measured in CP_OUT (attempt 1's), reused."""
    if os.environ.get("CP_REUSE", "on") != "on" or not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------------------------- device: the probe
@pytest.mark.timeout(6 * 3600)
def test_gather_cutoff_probe(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    GEA = importlib.reload(
        importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_gather_engine_ab")
    )
    SJ = importlib.reload(importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_section_jitter"))
    GH = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.gather_hide")
    GE = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.gather_engine")
    SG = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.single_gather")

    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "CP.2 measures DECODER_SKIP=decode"
    assert settings.get("PACKED_GATHER_HIDE") == "on", "CP.2 measures the gather-hide plans (PACKED_GATHER_HIDE=on)"
    assert settings.get("PACKED_GATHER_ENGINE") == "on", "the engine plan needs PACKED_GATHER_ENGINE=on"
    assert settings.get("SINGLE_GATHER_ENGINE") == "on", "the single engine plan needs SINGLE_GATHER_ENGINE=on"
    md, base = mode(), base_plan()
    if md == "ab2":
        for k, v in AB2_DEFAULTS.items():
            assert int(settings.get(k)) == v, f"AB.2 measures the shipped cutoffs: {k}={settings.get(k)} (want {v})"
    cells = _env_list("CP_CELLS", AB2_CELLS if md == "ab2" else CELLS)
    if cells == ["cp3"]:  # (CP.3's probe cells by name: a runner command line carries no quoted "|")
        cells = list(CP3_CELLS)
    cplans = {c: cell_plans(c) for c in cells}
    kinds = _env_list("CP_KINDS", ("steady", "resumed"))
    offs = [int(x) for x in _env_list("CP_OFFS", [str(o) for o in OFFS])]
    assert all(o % 32 == 0 for o in offs), offs
    n_rounds, n_st = _knob("CP_N", 16), _knob("CP_STAMPED", 3)
    rng = random.Random(_knob("CP_SEED", 1))
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    parsed = {c: parse_cell(c) for c in cells}
    cases = sorted({p[1] for p in parsed.values()})
    nmax = max(len(ALL_SEGS[c]) for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    hmax = max(p[3] for p in parsed.values()) + max(offs)
    assert hmax + max(max(ALL_SEGS[c]) for c in cases) <= want, (hmax, want)
    path = _out_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prior = _load_prior(path)
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    serial, tag = GEA.Serial(monkeypatch), GEA.Tag(monkeypatch)

    # which plan each packed chunk's Hide took (CP.3: Hide.mode, basic / engine), and its items
    ran = []
    orig_init = GH.Hide.__init__

    def _init(self, oc, split):
        orig_init(self, oc, split)
        info = []
        for s, r, ckv in self.items:
            info.append(
                (
                    int(s),
                    int(r.start),
                    int(getattr(ckv, "stripe", 0)),
                    int(getattr(ckv, "ratio", 0)),
                    int(getattr(ckv, "owners", 0)),
                    type(ckv).__name__,
                )
            )
        ran.append((self.mode, info))

    monkeypatch.setattr(GH.Hide, "__init__", _init)

    def plan_ctx(plan: str, case: str):
        st = ExitStack()
        if plan == "engine":
            st.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "on"))
            return st
        st.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "off"))
        if plan in RULE_PLANS:  # CP.3: the shipped choice, unforced, under this GATHER_ENGINE_RULE
            st.enter_context(_pc.switch("GATHER_ENGINE_RULE", RULE_PLANS[plan]))
            return st
        st.enter_context(GE.force(False))
        if case == "single":  # (the served request's basic: P.75's serial prefetch)
            st.enter_context(SG.force(False))
        return st

    report = {k: v for k, v in prior.items() if isinstance(k, str) and k.count("|") == 2}
    reused = sorted(report)
    report["meta"] = dict(
        mode=md,
        base=base,
        layers=list(layers),
        chunk=CHUNK,
        rounds=n_rounds,
        stamped=n_st,
        plans=cplans,
        offs=offs,
        seed=_knob("CP_SEED", 1),
        mixed={k: list(v[1]) for k, v in MIXED.items()},
        reused=reused,
        prior_meta=prior.get("meta"),
        head=os.popen("git rev-parse --short=11 HEAD").read().strip(),
    )

    def dump():
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(report, f, default=str, indent=1)
        os.replace(tmp, path)

    builds_all, wrong = 0, []
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    t_all = time.time()
    try:
        for name in cells:
            tcase, case, hs, h0 = parsed[name]
            plans = cplans[name]
            if case == "single":
                cell = SingleCell(runtime, kv, mesh_device, layers, h0, text)
            elif case == "1x8k":
                cell = _one8k_cell(SJ, runtime, kv, mesh_device, layers, h0, text)
            elif hs is None:
                cell = SJ.PackedCell(runtime, kv, mesh_device, layers, JITTER_CASE[case], h0, text)
            else:
                cell = _mix_cell(SJ, runtime, kv, mesh_device, layers, case, hs, text)
            run = _run_single if case == "single" else GEA._run
            stamped = case in SEGS  # (the exposed gathers: gather_hide's regions; 1x8k / single run none)
            pos = [0]

            def chunk(plan: str, mode: str = "wall"):
                """The previous chunk untimed, then the timed one at the next fresh position, under ``plan``."""
                cell.h = h0 + offs[pos[0] % len(offs)]
                pos[0] += 1
                with plan_ctx(plan, case):
                    run(cell, True)
                    ran.clear()
                    sg0 = SG.STATS["chunks"]
                    r = run(cell, False, mode, serial=serial, tag=tag)
                    sg1 = SG.STATS["chunks"]
                if case == "single":
                    got = ["engine" if sg1 > sg0 else "serial"]
                else:
                    got = [p for p, _ in ran] or ["none"]
                r["plan"], r["items"] = got, ran[0][1] if ran else None
                with plan_ctx(plan, case):
                    want_p = want_plan(case, plan, histories(name))
                r["want"] = want_p
                if got != [want_p]:
                    wrong.append((name, plan, mode, cell.h, got))
                # the items' history is the chunk's LONGEST segment history (OwnedRun(max(starts)))
                if ran and ran[0][1] and max(i[1] for i in ran[0][1]) != cell.h:
                    wrong.append((name, plan, mode, cell.h, "item start", [i[1] for i in ran[0][1]]))
                return r

            with ExitStack() as es:
                if case == "single":
                    es.enter_context(packed("off"))
                else:
                    es.enter_context(packed("on"))
                    es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                for kind in kinds:
                    cell.resumed = kind == "resumed"
                    key = f"{name}|{kind}"
                    old = prior.get(key) if isinstance(prior.get(key), dict) else None
                    if old is not None and all(p in old for p in plans) and all("device" in old[p] for p in plans):
                        print(f"CP2 {key}: reused (OV-147)", flush=True)
                        continue
                    # what to measure: a new cell every plan; a reused one only the plans it lacks (paired against a
                    # control basic) and the device ms of every plan
                    if old is None or md == "ab2":  # (ab2: a partial prior cell is measured again, whole)
                        old = None
                        rplans = list(plans)
                    else:
                        miss = [p for p in plans if p not in old]
                        rplans = (["basic"] + miss) if miss else []
                    dplans = list(plans)
                    res = {p: {"walls": [], "host": [], "exposed": [], "stamped": [], "plan": []} for p in rplans}
                    warm = {}
                    for p in dict.fromkeys(rplans + dplans):
                        w = warm_up(mesh_device, lambda p=p: round(chunk(p)["wall"], 1))
                        warm[p] = w.get("warm")
                        if stamped and p in rplans:
                            chunk(p, "stamps")  # (the stamps' programs once)
                    nb = None
                    diffs = {p: [] for p in rplans}
                    if rplans:
                        e0 = cache_entries(mesh_device)

                        def rounds(n):
                            for _ in range(n):
                                walls = {}
                                for p in rng.sample(rplans, len(rplans)):
                                    r = chunk(p)
                                    walls[p] = r["wall"]
                                    res[p]["walls"].append(round(r["wall"], 2))
                                    res[p]["host"].append(round(r["host"], 2))
                                    res[p]["plan"].extend(r["plan"])
                                for p in rplans:
                                    diffs[p].append(round(walls[p] - walls[base], 3))

                        rounds(n_rounds)
                        # OV-146's stop rule (cp2 only; AB.2: exactly CP_N rounds): a paired margin within 1x its IQR
                        # -> n_rounds more, once
                        close = [
                            p for p in rplans if md == "cp2" and p != base and abs(_med(diffs[p])) <= _iqr(diffs[p])
                        ]
                        if close:
                            print(f"CP2 {key}: {close} within 1x IQR after {n_rounds}: {n_rounds} more", flush=True)
                            rounds(n_rounds)
                        for _ in range(n_st if stamped else 0):
                            for p in rng.sample(rplans, len(rplans)):
                                r = chunk(p, "stamps")
                                res[p]["exposed"].append(round(r["exposed"], 3))
                                res[p]["stamped"].append(
                                    dict(
                                        exposed=round(r["exposed"], 3),
                                        regions=round(r["regions"], 3),
                                        serial=round(r["serial"], 3),
                                        by_type={k: round(v, 3) for k, v in r["by_type"].items()},
                                        n_regions=r["n_regions"],
                                        serial_kinds=r["serial_kinds"],
                                        items=r["items"],
                                    )
                                )
                        e1 = cache_entries(mesh_device)
                        nb = -1 if e0 is None or e1 is None else e1 - e0
                        builds_all = max(builds_all, nb)
                    # one profiled chunk a plan (one discarded first: the profiler's own first-run cost)
                    dev = {}
                    for p in dplans:
                        chunk(p, "prof")
                        dev[p] = round(chunk(p, "prof")["device"], 3)
                    row = dict(old) if old is not None else {}
                    sfx = "" if kind == "steady" else "_resumed"
                    newrows = {}
                    for p in rplans:
                        ws = res[p]["walls"]
                        newrows[p] = dict(
                            wall=_med(ws),
                            p10=round(_q(ws, 0.1), 3),
                            p90=round(_q(ws, 0.9), 3),
                            host=_med(res[p]["host"]),
                            exposed=_med(res[p]["exposed"]) if stamped else None,
                            plan=sorted(set(res[p]["plan"])),
                            **{
                                f"diff_vs_{base}": _med(diffs[p]),
                                f"slower_than_{base}": sum(d > 0 for d in diffs[p]),
                            },
                            diff_iqr=_iqr(diffs[p]),
                            rounds=len(ws),
                            walls=ws,
                            diffs=diffs[p],
                            exposed_runs=res[p]["exposed"],
                            stamped=res[p]["stamped"],
                            warm=warm.get(p),
                        )
                    if old is None:
                        row.update(newrows)
                        row["builds"] = nb
                    else:
                        if "basic" in newrows:  # (the control basic the missing plans are paired against)
                            row["basic_ctl"] = newrows.pop("basic")
                            row["builds_ctl"] = nb
                        row.update(newrows)
                    for p in plans:
                        row[p] = dict(row[p], device=dev[p])
                    report[key] = row
                    for p in plans:
                        tg = f"{md}_{tcase}_h{h0}_{p}"
                        _record(f"{tg}_device{sfx}_ms", dev[p])
                        if p not in newrows:
                            continue
                        rp = row[p]
                        _record(f"{tg}_{kind}_ms", rp["wall"])
                        _record(f"{tg}_{kind}_spread_ms", round(rp["p90"] - rp["p10"], 3))
                        _record(f"{tg}_{kind}_rounds", rp["rounds"])
                        if stamped:
                            _record(f"{tg}_exposed{sfx}_ms", rp["exposed"])
                        if p != base:  # (the paired per-round difference: not *_steady_ms, can be < 0)
                            if md == "ab2":
                                ab = f"ab2_{tcase}_h{h0}_{kind}_{p}_minus_{base}"
                                _record(f"{ab}_ms", rp[f"diff_vs_{base}"])
                                _record(f"{ab}_slower_rounds", rp[f"slower_than_{base}"])
                            else:
                                _record(f"{tg}_{kind}_vs_basic_ms", rp["diff_vs_basic"])
                                _record(f"{tg}_{kind}_slower_rounds", rp["slower_than_basic"])
                    print(
                        f"CP2 {key} (histories {list(hs) if hs else h0}, builds {nb}, "
                        f"{'reused + ' + str(rplans) if old is not None else 'new'}): "
                        + "; ".join(
                            f"{p} {row[p].get('plan')} wall {row[p]['wall']:.2f} (vs {base} "
                            f"{row[p].get(f'diff_vs_{base}')}, slower {row[p].get(f'slower_than_{base}')}/"
                            f"{row[p].get('rounds', len(row[p].get('walls', [])))}"
                            f", IQR {row[p].get('diff_iqr')}) exposed {row[p].get('exposed')} device "
                            f"{row[p]['device']}"
                            for p in plans
                        )
                        + f"; last plan seen {ran[0][0] if ran else 'none'}",
                        flush=True,
                    )
                    dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        report["wrong_plan"] = wrong
        report["seconds"] = round(time.time() - t_all, 1)
        for k, f in (("ab2", ab2_summary),) if md == "ab2" else (("crossover", crossover), ("fit", fit)):
            try:
                report[k] = f(report)
            except Exception as e:  # noqa: BLE001 (the summary only: every round is in the report)
                report[k] = f"{type(e).__name__}: {e}"
        dump()
    if md == "ab2":
        for c, v in report["ab2"].items() if isinstance(report["ab2"], dict) else []:
            print(
                f"AB2 {c}: {v['verdict']}; "
                + "; ".join(
                    f"{k} rule-longest {v[k]['diff_ms']} (IQR {v[k]['iqr_ms']}, slower {v[k]['slower']}/{v[k]['rounds']}"
                    f", p {v[k]['sign_p']}) plans {v[k]['plans']} device {v[k]['device']}"
                    for k in ("steady", "resumed")
                    if k in v
                ),
                flush=True,
            )
    else:
        print(f"CP2 crossover {json.dumps(report['crossover'], default=str)}", flush=True)
        print(
            f"CP2 fit {json.dumps({k: v for k, v in report['fit'].items() if k != 'points'} if isinstance(report['fit'], dict) else report['fit'], default=str)}",
            flush=True,
        )
    print(f"CP2 probe -> {path} ({time.time() - t_all:.0f} s)", flush=True)
    _record("cp_program_builds", builds_all)
    assert not wrong, f"CP.2: {len(wrong)} chunks ran another plan than switched: {wrong[:5]}"
    assert builds_all == 0, f"CP.2: {builds_all} program builds in a timed cell (fresh traffic must build nothing)"

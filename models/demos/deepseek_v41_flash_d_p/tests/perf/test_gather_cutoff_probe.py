# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CP.1 (OWNER 2026-12-15): the packed history-transfer plans' cutoffs, measured per packing against the SUM of the
chunk's histories. Measurement only: no model code or default changes.

A packed chunk's history transfers (tt/gather_hide.Hide) run one of three plans:
    basic   PB.3H / GH.1: whole items beside the attention phases (PACKED_LONG_HIDE=off, the engine off)
    long    PB.6L: pieces over every cover region (PACKED_LONG_HIDE=on and ``Hide._long_items``: an item's estimated
            gather outlasts one attention phase's cover), the engine off
    engine  GE.1 / GZ.1: the gather engine (PACKED_GATHER_ENGINE=on and the LONGEST segment history >=
            GATHER_ENGINE_MIN_HIST, 393216)

test_cutoff_bands (CPU, no device): from gather_hide's own estimate (``_long_items``: GATHER_FIXED_MS + owners x rows
an owner x REC / OWNED_BYTES_MS > COVER_ATTN_MS, every packing's items being owned groups) and gather_engine.use's
threshold, the per-segment history (and its sum per packing, every segment at the same history as the ladder) at
which long hiding engages and where the engine takes over, on every box of the spec. Records nothing gated; prints
the bands and writes them into CP_OUT.

test_gather_cutoff_probe (one model load, BATCH_SHARED: layers 0-20 under DECODER_SKIP=decode; the gate's packed env).
Cells (CP_CELLS, ``<case>|<history>``; default 4x2k at 262144 / 524288 and 8x1k at 131072 / 262144: sums ~1M / ~2M):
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
"""

from __future__ import annotations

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

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request: take this tree's)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("CP_CELLS", "CP_PLANS", "CP_KINDS", "CP_N", "CP_STAMPED", "CP_OUT", "CP_SEED", "CP_OFFS")
BATCH_LAYERS = "executed"
CELLS = ("4x2k|262144", "4x2k|524288", "8x1k|131072", "8x1k|262144")
PLANS = ("basic", "long", "engine")
SHIFT = 4096  # (test_packed_walls.SHIFT: segment k reads the text from k x SHIFT)
OFFS = (0, 512, 1024, 1536)  # fresh positions: the chunk's history moves by these, chunk by chunk
SEGS = {"4x2k": (2048,) * 4, "4x1792s": (1792, 1792, 1792, 1792, 1024), "8x1k": (1024,) * 8}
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
    return os.environ.get("CP_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/cp1/probe.json"


# ------------------------------------------------------------------------------------------------ CPU: the bands
def item_est_ms(h: int, sp: int, tp: int, chunk: int = CHUNK, ratio: int = SOURCE_RATIO) -> float:
    """gather_hide.Hide._long_items' estimate of one owned item (a source's group; OwnedRun.start = the longest
    segment history ``h``): GATHER_FIXED_MS + owners x (h // chunk) x (stripe // ratio) x REC / OWNED_BYTES_MS, with
    the compressed cache's geometry (tt/attention.WindowGeometry, tt/compressor.TtServedRows: TP-dedup, owners =
    every chip when tp > 1)."""
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide as GH
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather as HG

    w = chunk // sp
    stripe, owners = (w // tp, sp * tp) if tp > 1 else (w, sp)
    rows = (int(h) // chunk) * (stripe // ratio)
    return GH.GATHER_FIXED_MS + owners * rows * HG.REC / GH.OWNED_BYTES_MS


def bands(chunk: int = CHUNK) -> dict:
    """Per box: the first per-segment history (whole chunks of history, the estimate's own granularity) at which the
    long plan engages, the engine's threshold, and per packing the sums of histories of each band."""
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide as GH
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    eng = int(settings.get("GATHER_ENGINE_MIN_HIST"))
    out = {
        "constants": dict(
            GATHER_FIXED_MS=GH.GATHER_FIXED_MS,
            OWNED_BYTES_MS=GH.OWNED_BYTES_MS,
            COVER_ATTN_MS=GH.COVER_ATTN_MS,
            GATHER_ENGINE_MIN_HIST=eng,
            ratio=SOURCE_RATIO,
            chunk=chunk,
        ),
        "boxes": {},
    }
    for box, (sp, tp) in BOXES.items():
        c = 0
        while item_est_ms(c * chunk, sp, tp, chunk) <= GH.COVER_ATTN_MS:
            c += 1
        long_h = c * chunk
        row = dict(
            long_from=long_h,
            est_ms_at_long_from=round(item_est_ms(long_h, sp, tp, chunk), 3),
            est_ms_below=round(item_est_ms(long_h - chunk, sp, tp, chunk), 3),
            engine_from=eng,
            est_ms_at_engine=round(item_est_ms(eng, sp, tp, chunk), 3),
            packings={},
        )
        for case, lens in SEGS.items():
            n = len(lens)
            row["packings"][case] = dict(
                segments=n,
                basic_sum_below=n * long_h,
                long_sum=(n * long_h, n * eng - 1) if long_h < eng else None,
                engine_sum_from=n * eng,
            )
        out["boxes"][box] = row
    return out


def test_cutoff_bands():
    b = bands()
    print(f"CP1 constants {b['constants']}", flush=True)
    for box, r in b["boxes"].items():
        print(
            f"CP1 {box}: long from per-segment history {r['long_from']} (est {r['est_ms_below']} -> "
            f"{r['est_ms_at_long_from']} ms vs cover {b['constants']['COVER_ATTN_MS']}), engine from {r['engine_from']} "
            f"(est {r['est_ms_at_engine']} ms); "
            + "; ".join(
                f"{c}: basic sum < {p['basic_sum_below']}, long {p['long_sum']}, engine sum >= {p['engine_sum_from']}"
                for c, p in r["packings"].items()
            ),
            flush=True,
        )
    # the estimate depends on one history's bytes only (owners x rows an owner = the history / ratio rows), so every box
    # has the same band edges
    assert len({r["long_from"] for r in b["boxes"].values()}) == 1, b["boxes"]
    path = _out_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
    old["bands"] = b
    with open(path, "w") as f:
        json.dump(old, f, default=str, indent=1)


# --------------------------------------------------------------------------------------------- device: the probe
@pytest.mark.timeout(4 * 3600)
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

    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    assert settings.get("DECODER_SKIP") == "decode", "CP.1 measures DECODER_SKIP=decode"
    assert settings.get("PACKED_GATHER_HIDE") == "on", "CP.1 measures the gather-hide plans (PACKED_GATHER_HIDE=on)"
    assert settings.get("PACKED_GATHER_ENGINE") == "on", "the engine plan needs PACKED_GATHER_ENGINE=on"
    cells = _env_list("CP_CELLS", CELLS)
    plans = _env_list("CP_PLANS", PLANS)
    kinds = _env_list("CP_KINDS", ("steady", "resumed"))
    offs = [int(x) for x in _env_list("CP_OFFS", [str(o) for o in OFFS])]
    assert all(o % 32 == 0 for o in offs), offs
    n_rounds, n_st = _knob("CP_N", 8), _knob("CP_STAMPED", 3)
    rng = random.Random(_knob("CP_SEED", 1))
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    cases = sorted({c.split("|")[0] for c in cells})
    nmax = max(len(SEGS[c]) for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    hmax = max(int(c.split("|")[1]) for c in cells) + max(offs)
    assert hmax + max(max(SEGS[c]) for c in cases) <= want, (hmax, want)
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, (nmax - 1) * SHIFT + hmax + 2048 + CHUNK, CHUNK).tokens()
    serial, tag = GEA.Serial(monkeypatch), GEA.Tag(monkeypatch)

    # which plan each packed chunk's Hide took, and its items' estimate (gather_hide's own numbers)
    ran, items_force = [], [None]
    orig_init, orig_items = GH.Hide.__init__, GH.Hide._long_items

    def _long_items(self):
        return orig_items(self) if items_force[0] is None else bool(items_force[0])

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
        ran.append(("engine" if self.eng is not None else "long" if self.long else "basic", info))

    monkeypatch.setattr(GH.Hide, "_long_items", _long_items)
    monkeypatch.setattr(GH.Hide, "__init__", _init)

    def plan_ctx(plan: str):
        st = ExitStack()
        if plan == "engine":
            st.enter_context(_pc.switch("PACKED_LONG_HIDE", "on"))
            st.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "on"))
            return st
        st.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "off"))
        st.enter_context(GE.force(False))
        st.enter_context(_pc.switch("PACKED_LONG_HIDE", "off" if plan == "basic" else "on"))
        items_force[0] = {"long": True, "wide": False}.get(plan)

        def _undo():
            items_force[0] = None

        st.callback(_undo)
        return st

    want_plan = {"basic": "basic", "long": "long", "engine": "engine", "wide": "basic"}
    report = {"meta": dict(layers=list(layers), chunk=CHUNK, rounds=n_rounds, stamped=n_st, plans=plans, offs=offs)}
    try:
        report["bands"] = bands()
    except Exception as e:  # noqa: BLE001 (diagnostic only)
        report["bands"] = f"{type(e).__name__}: {e}"
    path = _out_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def dump():
        with open(path, "w") as f:
            json.dump(report, f, default=str, indent=1)

    builds_all, wrong = 0, []
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    t_all = time.time()
    try:
        for name in cells:
            case, h0 = name.split("|")[0], int(name.split("|")[1])
            cell = SJ.PackedCell(runtime, kv, mesh_device, layers, JITTER_CASE[case], h0, text)
            pos = [0]

            def chunk(plan: str, mode: str = "wall"):
                """The previous chunk untimed, then the timed one at the next fresh position, under ``plan``."""
                cell.h = h0 + offs[pos[0] % len(offs)]
                pos[0] += 1
                with plan_ctx(plan):
                    GEA._run(cell, True)
                    ran.clear()
                    r = GEA._run(cell, False, mode, serial=serial, tag=tag)
                got = [p for p, _ in ran]
                r["plan"], r["items"] = got, ran[0][1] if ran else None
                if got != [want_plan[plan]]:
                    wrong.append((name, plan, mode, cell.h, got))
                return r

            with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                for kind in kinds:
                    cell.resumed = kind == "resumed"
                    key = f"{name}|{kind}"
                    res = {p: {"walls": [], "host": [], "exposed": [], "stamped": []} for p in plans}
                    for p in plans:
                        w = warm_up(mesh_device, lambda p=p: round(chunk(p)["wall"], 1))
                        res[p]["warm"] = w.get("warm")
                        chunk(p, "stamps")  # (the stamps' programs once)
                    e0 = cache_entries(mesh_device)
                    diffs = {p: [] for p in plans}
                    for _ in range(n_rounds):
                        walls = {}
                        for p in rng.sample(plans, len(plans)):
                            r = chunk(p)
                            walls[p] = r["wall"]
                            res[p]["walls"].append(round(r["wall"], 2))
                            res[p]["host"].append(round(r["host"], 2))
                        if "basic" in walls:
                            for p in plans:
                                diffs[p].append(round(walls[p] - walls["basic"], 3))
                    for _ in range(n_st):
                        for p in rng.sample(plans, len(plans)):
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
                    row = {"builds": nb}
                    for p in plans:
                        ws = res[p]["walls"]
                        row[p] = dict(
                            wall=_med(ws),
                            p10=round(_q(ws, 0.1), 3),
                            p90=round(_q(ws, 0.9), 3),
                            host=_med(res[p]["host"]),
                            exposed=_med(res[p]["exposed"]),
                            diff_vs_basic=_med(diffs[p]) if diffs[p] else None,
                            slower_than_basic=sum(d > 0 for d in diffs[p]),
                            walls=ws,
                            exposed_runs=res[p]["exposed"],
                            stamped=res[p]["stamped"],
                            warm=res[p]["warm"],
                        )
                        tg = f"cp_{case}_p{h0}_{p}"
                        _record(f"{tg}_{kind}_ms", row[p]["wall"])
                        _record(f"{tg}_{kind}_spread_ms", round(row[p]["p90"] - row[p]["p10"], 3))
                        _record(f"{tg}_exposed{'' if kind == 'steady' else '_resumed'}_ms", row[p]["exposed"])
                    report[key] = row
                    print(
                        f"CP1 {key} (sum {h0 * len(SEGS[case])}, builds {nb}): "
                        + "; ".join(
                            f"{p} wall {row[p]['wall']:.2f} (p10-p90 {row[p]['p10']:.1f}-{row[p]['p90']:.1f}, vs basic "
                            f"{row[p]['diff_vs_basic']}, slower {row[p]['slower_than_basic']}/{n_rounds}) exposed "
                            f"{row[p]['exposed']:.2f} host {row[p]['host']:.1f}"
                            for p in plans
                        )
                        + f"; items {res[plans[0]]['stamped'][-1]['items'] if res[plans[0]]['stamped'] else None}",
                        flush=True,
                    )
                    dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        report["wrong_plan"] = wrong
        report["seconds"] = round(time.time() - t_all, 1)
        dump()
    print(f"CP1 probe -> {path} ({time.time() - t_all:.0f} s)", flush=True)
    _record("cp_program_builds", builds_all)
    assert not wrong, f"CP.1: {len(wrong)} chunks ran another plan than switched: {wrong[:5]}"

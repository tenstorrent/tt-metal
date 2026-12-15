# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""C12.1 (OWNER 2026-12-01, CPU only, no device): size the Galaxy's idle 12th column.

Since P1.6d every matmul runs on the 11 x 10 matmul grid (agent rule 18: at most 110 cores of a chip on matmul at
once); logical column 11 (10 cores) is idle while such a program runs. On one command queue a chip runs its programs
one after another (the gather-hide sub-devices of packed chunks are the only exception), so the idle-column time of a
chunk is the sum of the durations of the programs that do not use column 11.

Inputs (all kept files, nothing measured here):
- the newest per-op real-time-profiler rows kept by testing/profile.py (BRINGUP_PROFILE_OPS, layers 0-20 under
  DECODER_SKIP=decode): X.8 (single 8192 at 147456) and X.7 (single 5120 at 145408), in the spec's profiles dir;
- the current per-section device ms (slowest chip, steady chunk) of the latest final check: results/P1.Z.json (single
  8192 and the packed 4 x 2k ladder) and results/P1.Zb.json (single 5120), at 139264 and 1024000;
- the per-call device us of the projections changed since X.7 / X.8 (QB.1 wq_b, WA.4 wo_a, WB.1 wo_b), see CURRENT;
- results/GH.1_report.md: the packed chunk's gather-hide regions (which ones carry a gather) and their exposure.

Method: each op row gets a class (``classify``): MM = a matmul-only program (11 x 10, column 11 idle), CAP = a
non-matmul-only program held on the 11 x 10 grid (fused matmul phases or a core-count-dependent result: sparse_sdpa,
rope, rms_norm, mhc_post with stats, top-k, the engram pack; column 11 idle too), PART = the unpacked ring indexer
score (11 x 10 score + 2 all-gather workers on column 11), MOE (the MoE block's ops: full 12 x 10 grid), CCL and DM
(full grid or fabric ports). MM rows take today's per-call time (position-independent: projections); every other class
of a section is scaled so the section adds up to today's section time (``scale``).

    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.c12_idle_column [--json o.json] [--md t.md]
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
from collections import defaultdict
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2]
RESULTS = MODEL_DIR / "bringup" / "ledgers" / "galaxy_8x4-full" / "results"
PROFILES = Path(f"/scratch/{getpass.getuser()}/bringup/deepseek_v41_flash_d_p/profiles")
OPS_8192 = "X.8_20261119T002217.json"  # single 8192 at 147456, layers 0-20, per-op rows
OPS_5120 = "X.7_20261118T234310.json"  # single 5120 at 145408

MM = {"linear", "matmul", "experimental.minimal_matmul", "bringup.grouped_matmul", "bmm"}
CAP = {
    "bringup.sparse_sdpa",
    "bringup.rotary_embedding_indexed",
    "bringup.rms_norm",
    "bringup.mhc_post",
    "bringup.mhc_pre",
    "bringup.topk_large_indices",
}
CCL_MARK = ("all_gather", "all_to_all", "reduce_scatter", "_send", "fabric_")
CLASSES = ("MM", "CAP", "PART", "MOE", "CCL", "DM")
IDLE = ("MM", "CAP")  # column 11 idle

# sections that exist today but not in the X.7 / X.8 rows (PB.BM, packed paths): their class
NEW_SECTIONS = {
    "indexer_gather": "DM",  # block_gather (data movement, whole grid)
    "indexer_bmax": "DM",  # (PB.FBM's block_max_bf16, removed by MW.1)
    "chunk_input": "DM",
    "history_gather": "CCL",  # packed: gathers on the gather sub-device (column 11) or serial
    "indexer_keys": "DM",  # packed: index-key decodes (DRAM-bound) + owned key sends
    "attn_region": "CCL",  # packed: window rows -> glued_send (fabric) + the row copies
    "attn_index": "DM",
    "attn_table": "DM",
}
SKIP_SECTIONS = {"secmax", "TOTAL"}

# today's per-call device ms of the projections that changed after X.7 / X.8 (slowest chip, real-time profiler)
CURRENT = {
    # (op, signature) -> {rows a chip: ms}
    ("linear", "x1280 bfp8 · 1280x32768"): {256: 4.13 / 21, 160: 0.1514},  # wq_b: QB.1 (bank, 21 calls), DS41-405
    ("matmul", "x4096 bfp8 · 8x4096x1024"): {256: 0.1328, 160: 0.1142},  # wo_a: WA.4 / WA.5 (bank-local)
    ("linear", "x8192 bfp8 · 8192x5120"): {256: 0.15767},  # wo_b: WB.1's "today" (256 rows); 160 rows: X.7's own
}
PACKED_WQB = 4.38 / 21  # QB.1: wq_b a 4 x 2k chunk


def classify(op: str, section: str, packed: bool = False) -> str:
    """The column-11 class of one program (see the module docstring)."""
    if op in MM:
        return "MM"
    if op.startswith(("bringup.moe_block", "bringup.ds41.moe_block")):  # (the November records; DS.4 names)
        return "MOE"
    if op == "bringup.ring_indexer_score_dsa":
        return "CAP" if packed else "PART"  # packed (PB.KR keys_gathered): 11 x 10, no all-gather workers
    if op in CAP or (op == "bringup.mhc_pre_xing_pack" and section == "engram_add"):
        return "CAP"
    if any(m in op for m in CCL_MARK):
        return "CCL"
    return "DM"


def section_of(op: str, section: str) -> str:
    """Today's profile section of an old row (PB.BM split the indexer's top-k into a section of its own)."""
    if section == "indexer" and op == "bringup.topk_large_indices":
        return "indexer_topk"
    return section


def rows_a_chip(shape: str) -> int:
    m = re.match(r"(?:\d+x)?(\d+)x\d+", shape)
    return int(m.group(1)) if m else 0


def current_ms(row: dict, packed: bool = False) -> float:
    """A row's device ms today: the measured per-call ms of a changed projection, else the row's own."""
    if row["op"] in MM:
        for (op, sig), by_rows in CURRENT.items():
            if row["op"] == op and sig in row["shape"]:
                r = rows_a_chip(row["shape"])
                if packed and sig.startswith("x1280"):
                    return PACKED_WQB * row["calls"]
                if r in by_rows:
                    return by_rows[r] * row["calls"]
    return row["ms"]


def load_ops(path: Path) -> dict:
    return json.loads(Path(path).read_text())["ops"]


def is_wqb(row: dict) -> bool:
    return row["op"] == "linear" and "1280x32768" in row["shape"]


def per_layer(ops: dict, packed: bool = False) -> dict:
    """{(layer, section): {class: ms}} of a per-op profile, MM rows at today's per-call time. Marks (keys with "_",
    not classes): attention "_pre_wqb" = its CCL / DM rows before wq_b that do not read q (the window rows, the
    index table: inputs kv and the indexer's top-k), "_wqb" = wq_b; indexer "_pre_mm" / "_pre_cap" = its MM / CAP
    rows before the score (the query and gate projections and their rope: they do not read the compressor's output)."""
    out = defaultdict(lambda: defaultdict(float))
    for key, rows in ops.items():
        layer, sec = key.split(".", 1)
        L = int(layer[1:])
        seen_wqb = seen_score = False
        for r in rows:
            c, ms = classify(r["op"], sec, packed), current_ms(r, packed)
            out[(L, section_of(r["op"], sec))][c] += ms
            if sec == "attention":
                if is_wqb(r):
                    seen_wqb = True
                    out[(L, sec)]["_wqb"] += ms
                elif not seen_wqb and c in ("CCL", "DM") and "x1280" not in r["shape"]:
                    out[(L, sec)]["_pre_wqb_" + c.lower()] += ms
                elif seen_wqb and r["op"] == "bringup.rotary_embedding_indexed" and "_rope_q" not in out[(L, sec)]:
                    out[(L, sec)]["_rope_q"] += ms  # (q's rope: reads wq_b's output only)
                elif r["op"] == "bringup.sparse_sdpa":
                    seen_wqb = False
            if sec == "indexer":
                if r["op"] == "bringup.ring_indexer_score_dsa":
                    seen_score = True
                elif not seen_score and c in ("MM", "CAP"):
                    out[(L, sec)]["_pre_" + c.lower()] += ms
    return out


def sections_now(metrics: dict, prefix: str, pos: int) -> dict:
    """Today's per-section device ms (slowest chip) of one rung: {section: ms}, 'TOTAL' the chunk."""
    out = {}
    pat = re.compile(re.escape(prefix) + r"(?:(\w+?)_)?p" + str(pos) + r"_tagentic_cc")
    for k, v in metrics.items():
        m = pat.fullmatch(k)
        if m and isinstance(v.get("value"), (int, float)):
            out[m.group(1) or "TOTAL"] = float(v["value"])
    return out


def scale(old: dict, now: dict) -> tuple[dict, dict]:
    """Per layer and section, today's ms per class: MM as computed, every other class of a section scaled so the
    section adds up to today's time. Returns ({(layer, section): {class: ms}}, {section: note})."""
    by_sec = defaultdict(lambda: defaultdict(float))
    for (layer, sec), cl in old.items():
        for c, ms in cl.items():
            by_sec[sec][c] += ms
    notes, factor = {}, {}
    for sec, cl in by_sec.items():
        t = now.get(sec)
        if t is None:
            factor[sec] = (0.0, 0.0)
            notes[sec] = "not a section today: dropped"
            continue
        mm = cl.get("MM", 0.0)
        rest = sum(v for c, v in cl.items() if c in CLASSES and c != "MM")
        if t < mm:  # composition changed: today's section is smaller than its matmuls were
            factor[sec] = (t / mm if mm else 0.0, 0.0)
            notes[sec] = f"today {t:.2f} < matmuls {mm:.2f}: matmuls scaled down, nothing else"
        else:
            factor[sec] = (1.0, (t - mm) / rest if rest else 0.0)
            if not rest and t - mm > 0.05:
                notes[sec] = f"{t - mm:.2f} ms of today's section not in the old rows (unclassified)"
    out = {}
    for (layer, sec), cl in old.items():
        fm, fr = factor[sec]
        out[(layer, sec)] = {c: ms * (fm if c in ("MM", "_wqb", "_pre_mm") else fr) for c, ms in cl.items()}
    for sec, t in now.items():  # sections the old rows do not have
        if sec in by_sec or sec in SKIP_SECTIONS or t <= 0:
            continue
        cls = NEW_SECTIONS.get(sec, "DM")
        out[(-1, sec)] = {cls: t}
        notes[sec] = f"new section, all {cls} (no per-layer split)"
    return out, notes


def totals(cells: dict) -> dict:
    t = defaultdict(float)
    for cl in cells.values():
        for c, ms in cl.items():
            t[c] += ms
    t["IDLE"] = sum(t[c] for c in IDLE)
    t["ALL"] = sum(t[c] for c in CLASSES)
    return dict(t)


def layer_table(cells: dict) -> dict:
    """{layer: {class: ms, 'IDLE', 'ALL'}} (layer -1: sections without a per-layer split)."""
    by = defaultdict(lambda: defaultdict(float))
    for (layer, _), cl in cells.items():
        for c, ms in cl.items():
            by[layer][c] += ms
    for layer, cl in by.items():
        cl["IDLE"] = sum(cl[c] for c in IDLE)
        cl["ALL"] = sum(cl[c] for c in CLASSES)
    return {k: dict(v) for k, v in sorted(by.items())}


# ------------------------------------------------------------------ dependency-free CCL / data movement
# The block graph (reference/ds41_ref.block_steps): engram_rows <- (host); engram_kv <- engram_rows; q_a, kv,
# compressor <- attn_norm; indexer <- attn_norm, q_resid (+ compressed); attention <- q_resid, kv, compressed, topk.
# Inside attention: wq_b and q's rope <- q_resid only; the window rows (kv) and the history are not their inputs.
GH1_SERIAL_1M = 1.1  # GH.1 sec. 1: L8 / L14 history rows no region before their reader takes, sent serially (est)


def region_layer(name: str) -> int:
    """GH.1's region name -> the layer whose compute it hides behind ("('dec',)": layer 2's decodes)."""
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else 2


def candidates(cells: dict, layers: dict, case: str, regions: list | None = None, pos: int = 0) -> list[dict]:
    """The CCL / data-movement programs with no data dependency on the matmul-only programs beside which they could
    run on column 11: their ms today, the reader, and the cover = the MM time (matmul-only) and the idle-column time
    (MM + CAP) between their producer and their first reader that no gather uses yet. saving_ub = min(ms, idle
    cover): the upper bound (the moved program as fast on column 11 as on its own grid, no slowdown of the compute
    beside it); saving_mm_only = min(ms, MM cover)."""
    get = lambda layer, sec, *cls: sum(cells.get((layer, sec), {}).get(c, 0.0) for c in cls)  # noqa: E731
    packed = regions is not None
    busy = {region_layer(n) for n, has, _, _ in regions or () if has and n.startswith("('attn'")}
    busy_tails = {region_layer(n) for n, has, _, _ in regions or () if has and n.startswith("('tails'")}
    att_idle = lambda L: get(L, "attention", "MM", "CAP")  # noqa: E731

    def free_idle(L):  # a layer's idle-column time that no packed region's gather uses
        return layers.get(L, {}).get("IDLE", 0.0) - (att_idle(L) if L in busy else 0.0)

    def free_mm(L):
        return layers.get(L, {}).get("MM", 0.0) - (get(L, "attention", "MM") if L in busy else 0.0)

    out = []
    src = [2, 8, 14]

    def pre_reader(s):  # a source layer's own idle time before its indexer score (q_a, kv, indexer projections)
        mm = get(s, "q_a", "MM") + get(s, "compressor", "MM") + (0 if s in busy_tails else get(s, "indexer", "_pre_mm"))
        cap = get(s, "q_a", "CAP") + get(s, "kv", "CAP") + (0 if s in busy_tails else get(s, "indexer", "_pre_cap"))
        return mm, mm + cap

    if not packed:
        # 1. the single request's serial history all-gather (the engram_rows section, at the first engram wait: the
        #    compressed-KV history of the three KV sources packed and all-gathered; X.6 / X.8 rows), readers: each
        #    source's own indexer / attention. Split evenly over the sources (X.8: 3 equal gathers).
        hist = get(1, "engram_rows", "CCL", "DM")
        prev = 0
        for s in src:
            pm, pi = pre_reader(s)
            out.append(
                dict(
                    what=f"history all-gather + pack of source L{s} (engram_rows, L1)",
                    ms=hist / 3,
                    ccl=get(1, "engram_rows", "CCL") / 3,
                    dep="the cache (earlier chunks) only",
                    reader=f"L{s} indexer / attention",
                    cover_mm=sum(free_mm(L) for L in range(prev, s)) + pm,
                    cover_idle=sum(free_idle(L) for L in range(prev, s)) + pi,
                    span=list(range(prev, s + 1)),
                    wide=True,
                )
            )
            prev = s
    else:
        # 1'. what GH.1's plan (b) leaves exposed: the regions' overruns and stalls, plus (1M) the serial remainders.
        #     Cover: the idle-column time outside the gather-carrying regions before the reader.
        regs = regions or []
        s2 = sum(e for n, _, e, _ in regs if region_layer(n) <= 2)
        rest = sum(e for n, _, e, _ in regs if region_layer(n) > 2) + (GH1_SERIAL_1M if pos >= 1000000 else 0.0)
        pm, pi = pre_reader(2)
        out.append(
            dict(
                what="GH.1 b: exposed sends of source L2 (regions attn 0-2, decodes, tails 2, top-k 2)",
                ms=s2,
                ccl=s2,
                k_ccl=1.0,
                dep="the cache (earlier chunks) only",
                reader="L2 indexer / attention",
                cover_mm=free_mm(0) + free_mm(1) + pm,
                cover_idle=free_idle(0) + free_idle(1) + pi,
                span=[0, 1, 2],
                wide=True,
            )
        )
        out.append(
            dict(
                what="GH.1 b: exposed sends of sources L8 / L14 (later regions"
                + (", + serial remainders ~1.1 ms)" if pos >= 1000000 else ")"),
                ms=rest,
                ccl=rest,
                k_ccl=1.0,
                dep="the cache (earlier chunks) only",
                reader="L8 / L14 indexer / attention",
                cover_mm=sum(free_mm(L) for L in range(3, 14)),
                cover_idle=sum(free_idle(L) for L in range(3, 14)),
                span=list(range(3, 14)),
                wide=True,
            )
        )
    # 2. the compressor's gathers and row copies (its CCL + DM), readers: the layer's indexer score and attention;
    #    independent of q_a, kv and the indexer's projections
    for L in sorted({L for (L, s) in cells if s == "compressor" and L >= 0}):
        ms = get(L, "compressor", "CCL", "DM")
        pm, pi = pre_reader(L)
        pm, pi = pm - get(L, "compressor", "MM"), pi - get(L, "compressor", "MM")  # (its own linear is the producer)
        if ms > 0:
            out.append(
                dict(
                    what=f"compressor gathers + row copies L{L}",
                    ms=ms,
                    ccl=get(L, "compressor", "CCL"),
                    dep="attn_norm (the compressor's linear)",
                    reader=f"L{L} indexer score / attention",
                    cover_mm=pm,
                    cover_idle=pi,
                    span=[L],
                )
            )
    # 3. engram_kv's all_to_all: the whole engram_kv step depends on the host's engram rows only, so it can run a
    #    layer early, its all_to_all beside the previous layer's compute
    for L in sorted({L for (L, s) in cells if s == "engram_kv" and L >= 0}):
        out.append(
            dict(
                what=f"engram_kv all_to_all L{L}",
                ms=get(L, "engram_kv", "CCL"),
                ccl=get(L, "engram_kv", "CCL"),
                dep="the engram rows (host) -> engram_kv's matmul",
                reader=f"L{L} engram_add",
                cover_mm=free_mm(L - 1),
                cover_idle=free_idle(L - 1),
                span=[L - 1],
            )
        )
    # 4. the attention's window-row / index-table work before wq_b (inputs kv and the top-k), beside wq_b and q's rope
    if not packed:
        for L in sorted({L for (L, s) in cells if s == "attention" and L >= 0}):
            ms = get(L, "attention", "_pre_wqb_ccl", "_pre_wqb_dm")
            if ms > 0:
                out.append(
                    dict(
                        what=f"attention window rows / index table L{L}",
                        ms=ms,
                        ccl=get(L, "attention", "_pre_wqb_ccl"),
                        dep="kv, the top-k",
                        reader=f"L{L} sparse_sdpa",
                        cover_mm=get(L, "attention", "_wqb"),
                        cover_idle=get(L, "attention", "_wqb", "_rope_q"),
                        span=[L],
                    )
                )
    else:  # packed: the window rows' glued_send (fabric) of every layer (attn_region section)
        free = [L for (L, s) in cells if s == "attention" and L >= 0 and L not in busy]
        out.append(
            dict(
                what=f"attn_region (window rows -> glued_send), {len(free)} layers without a gather region",
                ms=get(-1, "attn_region", "CCL") * len(free) / max(1, len(layers) - 2),
                ccl=get(-1, "attn_region", "CCL") * len(free) / max(1, len(layers) - 2),  # (+ row copies: K_HBAG)
                dep="kv",
                reader="each layer's sparse_sdpa",
                cover_mm=sum(get(L, "attention", "_wqb") for L in free),
                cover_idle=sum(get(L, "attention", "_wqb", "_rope_q") for L in free),
                span=free,
            )
        )
    # covers: the per-layer candidates first; a wide one (a history source over several layers) gets what they leave
    used = {k: defaultdict(float) for k in ("ub", "mm", "real")}
    for c in sorted(out, key=lambda c: c.get("wide", False)):
        cov = {"ub": c["cover_idle"], "mm": c["cover_mm"], "real": c["cover_idle"]}
        if c.get("wide"):
            for k in cov:
                cov[k] -= sum(used[k][L] for L in c["span"])
        cov = {k: max(0.0, v) for k, v in cov.items()}
        k_ccl = c.get("k_ccl", K_HBAG)
        c["saving_ub"] = min(c["ms"], cov["ub"])
        c["saving_mm_only"] = min(c["ms"], cov["mm"])
        c["saving_real"] = realistic(c["ccl"], c["ms"] - c["ccl"], cov["real"], k_ccl)
        c["cover_left"] = cov
        if not c.get("wide"):
            stretched = min(cov["real"], c["ccl"] * k_ccl + (c["ms"] - c["ccl"]) * K_DM)
            for k, u in (("ub", c["saving_ub"]), ("mm", c["saving_mm_only"]), ("real", stretched)):
                for L in c["span"]:
                    used[k][L] += u / len(c["span"])
    return out


K_HBAG = 2.4  # DS41-337: a high_bw_all_gather on the gather column vs serial (its workers far from the Ethernet cores)
K_DM = 12.0  # a whole-grid data-movement program on 10 cores instead of 120 (proportional; DS41-337 measured the
#              gather side only: this is an assumption, see the report)


def realistic(ccl: float, dm: float, cover: float, k_ccl: float = K_HBAG, k_dm: float = K_DM) -> float:
    """The device ms a chunk saved when ``ccl`` ms of collectives (k_ccl x slower on the column) and then ``dm`` ms
    of data movement (k_dm x slower) move beside ``cover`` ms of idle-column compute: each hides as far as the cover
    left takes its stretched time; the rest of it stays on the critical path at its own grid's speed."""
    a = min(ccl, cover / k_ccl)
    left = max(0.0, cover - a * k_ccl)
    return a + min(dm, left / k_dm)


# ------------------------------------------------------------------ the packed chunk's regions (GH.1, b)
def gh1_regions(md: str) -> dict:
    """results/GH.1_report.md's per-region tables: {cell: [(region, b_has_piece, b_exposed, b_compute)]}."""
    out, cell = {}, None
    for line in md.splitlines():
        m = re.match(r"### (lanes\w+): per region", line)
        if m:
            cell = m.group(1)
            out[cell] = []
            continue
        if cell and line.startswith("| ('"):
            p = [x.strip() for x in line.strip("|").split("|")]
            if len(p) < 11:
                continue
            has = bool(p[6] or p[7])
            comp = p[9].split("/")[0].strip()
            out[cell].append((p[0], has, float(p[10].strip("*") or 0), float(comp) if comp not in ("", "-") else 0.0))
        elif cell and line.startswith("| sum"):
            cell = None
    return out


def analyse(profiles: Path = PROFILES, results: Path = RESULTS) -> dict:
    z = json.loads((results / "P1.Z.json").read_text())["metrics"]
    zb = json.loads((results / "P1.Zb.json").read_text())["metrics"]
    cases = {
        "single8192": (OPS_8192, z, "steady_device_ms_", False),
        "single5120": (OPS_5120, zb, "steady_device_ms_", False),
        "packed4x2k": (OPS_8192, z, "ladder_lanes4x2k_steady_device_ms_", True),
    }
    regions = gh1_regions((results / "GH.1_report.md").read_text())
    res = {}
    for case, (prof, met, pre, packed) in cases.items():
        ops = load_ops(profiles / prof)
        old = per_layer(ops, packed)
        for pos in (139264, 1024000):
            now = sections_now(met, pre, pos)
            cells, notes = scale(old, now)
            layers = layer_table(cells)
            tot = totals(cells)
            reg = None
            if packed:
                reg = regions.get("lanes4x2k_p1024000" if pos == 1024000 else "lanes4x2k_p131072", [])
            cand = candidates(cells, layers, case, reg, pos)
            r = dict(
                total_now=now.get("TOTAL"),
                classes=tot,
                layers=layers,
                notes=notes,
                candidates=cand,
                saving_ub=sum(c["saving_ub"] for c in cand),
                saving_mm_only=sum(c["saving_mm_only"] for c in cand),
                saving_real=sum(c["saving_real"] for c in cand),
            )
            if packed:
                r["regions"] = reg
                r["region_compute_with_gather"] = sum(c for _, has, _, c in reg if has)
                r["region_exposed"] = sum(e for *_, e, _ in reg)
            res[f"{case}_p{pos}"] = r
    return res


def kind(what: str) -> str:
    """A candidate's kind (its row in the summary table)."""
    for k in ("history all-gather", "GH.1 b: exposed sends of source L2", "GH.1 b: exposed sends of sources"):
        if what.startswith(k):
            return what.split(" (")[0] if k == "history all-gather" else what
    return re.sub(r" L\d+$", "", what)


def render(res: dict) -> str:
    """The report's tables (markdown)."""
    keys = list(res)
    f = lambda x: f"{x:.2f}"  # noqa: E731
    out = ["### Table 1: device ms a chunk by column-11 class (slowest chip per section, layers 0-20)", ""]
    out.append(
        "| case | chunk device ms | sum of sections | **MM (matmul-only)** | CAP | **idle column (MM + CAP)** | PART | MOE | CCL | DM |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        r, c = res[k], res[k]["classes"]
        out.append(
            f"| {k} | {f(r['total_now'])} | {f(c['ALL'])} | **{f(c.get('MM', 0))}** | {f(c.get('CAP', 0))} | "
            f"**{f(c['IDLE'])}** | {f(c.get('PART', 0))} | {f(c.get('MOE', 0))} | {f(c.get('CCL', 0))} | "
            f"{f(c.get('DM', 0))} |"
        )
    out += ["", "### Table 2: per layer, MM (matmul-only) / idle column (MM + CAP), ms", ""]
    out.append("| layer | " + " | ".join(keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    layers = sorted({int(L) for k in keys for L in res[k]["layers"]})
    for L in layers:
        cells = []
        for k in keys:
            cl = res[k]["layers"].get(L) or res[k]["layers"].get(str(L)) or {}
            cells.append(f"{f(cl.get('MM', 0))} / {f(cl.get('IDLE', 0))}")
        out.append(f"| {'(no layer)' if L < 0 else 'L' + str(L)} | " + " | ".join(cells) + " |")
    out += ["", "### Table 3: dependency-free CCL / data movement and the possible saving a chunk (ms)", ""]
    out.append(
        "| case | candidate | ms today | of it CCL | saving upper bound (idle cover) | matmul-only cover | realistic |"
    )
    out.append("|---|---|---|---|---|---|---|")
    for k in keys:
        agg = {}
        for c in res[k]["candidates"]:
            a = agg.setdefault(kind(c["what"]), [0.0] * 5)
            for i, x in enumerate(("ms", "ccl", "saving_ub", "saving_mm_only", "saving_real")):
                a[i] += c[x]
        for name, a in agg.items():
            out.append(f"| {k} | {name} | " + " | ".join(f(x) for x in a) + " |")
        r = res[k]
        out.append(
            f"| {k} | **total** | | | **{f(r['saving_ub'])}** | {f(r['saving_mm_only'])} | **{f(r['saving_real'])}** |"
        )
    return "\n".join(out) + "\n"


SOURCE = Path(__file__).resolve().parent / "c12_report.md"  # the report's text; the tables come from render()
MARK = "<!-- TABLES: tests/perf/c12_idle_column.render -->"
REPORT = RESULTS / "C12.1_report.md"


def write_report(res: dict, path: Path = REPORT) -> str:
    """results/C12.1_report.md = c12_report.md with the tables rendered at MARK (a results/<task>_*.md is the gate's
    own output, F292: the gate's test writes it)."""
    text = SOURCE.read_text()
    assert text.count(MARK) == 1, MARK
    out = text.replace(MARK, render(res).rstrip("\n"))
    Path(path).write_text(out)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None, help="write the report's tables (markdown) here")
    ap.add_argument("--report", action="store_true", help="write results/C12.1_report.md")
    a = ap.parse_args(argv)
    res = analyse()
    for k, r in res.items():
        c = r["classes"]
        print(
            f"{k:24s} total {r['total_now']:7.2f} | MM {c.get('MM', 0):6.2f} CAP {c.get('CAP', 0):6.2f} "
            f"IDLE {c['IDLE']:6.2f} | PART {c.get('PART', 0):5.2f} MOE {c.get('MOE', 0):6.2f} "
            f"CCL {c.get('CCL', 0):5.2f} DM {c.get('DM', 0):5.2f} | ub {r['saving_ub']:.2f} mm-only {r['saving_mm_only']:.2f}"
            f" real {r['saving_real']:.2f}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))
    if a.md:
        Path(a.md).write_text(render(res))
    if a.report:
        write_report(res)


if __name__ == "__main__":
    main()

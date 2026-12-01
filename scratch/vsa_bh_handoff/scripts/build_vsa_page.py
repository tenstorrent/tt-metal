"""Builds the VSA floor explainer page (inline SVG). Usage: build_vsa_page.py [DATA_DIR] [OUT_HTML]
DATA_DIR holds grid_roles.json (core_roles.py --json) and group_times.json (analyze_sum_profile.py --roles --json).
Numbers in the prose and tables are literals in this file: edit them for a new arch or build."""
import os
import sys

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page_data")
import random

OUT = sys.argv[2] if len(sys.argv) > 2 else "vsa-wh-floor.html"


def arrow_defs(mid):
    return (
        f'<defs><marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>'
    )


# ---------------------------------------------------------------- diagram 1: the VSA flow in one attention layer
def flow_svg():
    boxes = [
        ("Request layout", "pipeline_minimax_h3.py:1849  _vsa_geometry", False),
        ("Geometry: 64-token tiles", "vsa_geometry.py:230  build_vsa_geometry", False),
        ("Prepass (routing)", "vsa_prepass.py:77  VSAPrepass → BlockTopKRouting", False),
        ("Sparse ring SDPA (fine attention)", "attention_minimax_h3.py:555 → sparse_ring_sdpa", True),
        ("Gate and sum", "attention_minimax_h3.py:770", False),
    ]
    labels = [
        "prefix segments + video grid (per request)",
        "per tile: dense row? top-k candidate?",
        "block_mask: which K tiles each Q tile keeps",
        "fine output (exact attention, kept tiles only)",
    ]
    x, w, h, step = 70, 330, 58, 100
    s = [
        f'<svg viewBox="0 0 760 {len(boxes) * step}" role="img" aria-label="VSA flow in one attention layer: '
        "the pipeline builds a tile geometry, the prepass picks which key tiles each query tile keeps, the sparse "
        'op computes exact attention over those tiles, and a gate adds the coarse output.">',
        arrow_defs("a1"),
    ]
    for i, (title, code, hot) in enumerate(boxes):
        y = 8 + i * step
        cls = "box hot" if hot else "box"
        s.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>')
        s.append(f'<text class="bt" x="{x + 14}" y="{y + 24}">{title}</text>')
        s.append(f'<text class="code" x="{x + 14}" y="{y + 44}">{code}</text>')
        if i < len(boxes) - 1:
            ay0, ay1 = y + h, y + step
            s.append(
                f'<line class="ln" x1="{x + w / 2}" y1="{ay0}" x2="{x + w / 2}" y2="{ay1 - 1}" marker-end="url(#a1)"/>'
            )
            s.append(f'<text class="lab" x="{x + w / 2 + 12}" y="{(ay0 + ay1) / 2 + 4}">{labels[i]}</text>')
    # coarse_out bypass: prepass -> gate, on the left
    y3, y5 = 8 + 2 * step + h / 2, 8 + 4 * step + h / 2
    s.append(
        f'<polyline class="ln dash" points="{x},{y3} {x - 40},{y3} {x - 40},{y5} {x - 2},{y5}" fill="none" marker-end="url(#a1)"/>'
    )
    s.append(
        f'<text class="lab" transform="translate({x - 48},{(y3 + y5) / 2}) rotate(-90)" text-anchor="middle">coarse_out (pooled attention)</text>'
    )
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- diagram 2: blocks, mask, pieces
def mask_svg():
    random.seed(7)
    rows, cols, bpp = 8, 24, 8
    cw, ch, x0, y0 = 22, 22, 150, 46
    s = [
        f'<svg viewBox="0 0 720 {y0 + rows * ch + 92}" role="img" aria-label="The block mask: each row is one '
        "64-row query block, each column one 64-key block. Key blocks are grouped eight at a time into 512-key "
        "pieces, which is the unit the kernel streams. A piece is streamed if any query block on the core keeps "
        'one of its blocks.">',
        arrow_defs("a2"),
    ]
    kept = {(r, random.randrange(cols)) for r in range(rows) for _ in range(2)}
    # piece headers
    for p in range(cols // bpp):
        px = x0 + p * bpp * cw
        s.append(f'<rect class="piece" x="{px}" y="{y0 - 30}" width="{bpp * cw - 4}" height="22" rx="4"/>')
        s.append(
            f'<text class="lab" x="{px + (bpp * cw - 4) / 2}" y="{y0 - 15}" text-anchor="middle">piece {p}: 8 K blocks = 512 keys</text>'
        )
    for r in range(rows):
        s.append(f'<text class="lab" x="{x0 - 10}" y="{y0 + r * ch + 15}" text-anchor="end">Q block {r}</text>')
        for c in range(cols):
            cls = "cell on" if (r, c) in kept else "cell"
            s.append(
                f'<rect class="{cls}" x="{x0 + c * cw}" y="{y0 + r * ch}" width="{cw - 3}" height="{ch - 3}" rx="2"/>'
            )
    yb = y0 + rows * ch + 22
    s.append(f'<text class="lab" x="{x0}" y="{yb}">columns: 64-key blocks of the whole sequence (3840 at UC6)</text>')
    s.append(f'<rect class="cell on" x="{x0}" y="{yb + 14}" width="14" height="14" rx="2"/>')
    s.append(f'<text class="lab" x="{x0 + 22}" y="{yb + 26}">kept: this Q block attends these 64 keys exactly</text>')
    s.append(f'<rect class="cell" x="{x0 + 360}" y="{yb + 14}" width="14" height="14" rx="2"/>')
    s.append(f'<text class="lab" x="{x0 + 382}" y="{yb + 26}">dropped (covered only by coarse_out)</text>')
    s.append(
        f'<text class="lab" x="{x0}" y="{yb + 52}">rows: 64-query blocks; each core holds ~105 of them (all heads)</text>'
    )
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- diagram 3: a core, its L1, and passes
def pass_svg():
    s = [
        '<svg viewBox="0 0 760 330" role="img" aria-label="One worker core holds about 105 query blocks but its '
        "L1 fits only about 6 at a time next to the K/V buffers, so it runs 18 passes. Every pass streams all 472 "
        'K/V pieces of the ring again.">',
        arrow_defs("a3"),
    ]
    # 105 blocks in groups of 6
    x0, y0, cw = 20, 40, 6.6
    s.append(f'<text class="bt" x="{x0}" y="{y0 - 14}">The core\'s ~105 Q blocks, split into passes of 6</text>')
    for i in range(105):
        g = i // 6
        cls = "qb a" if g % 2 == 0 else "qb b"
        s.append(f'<rect class="{cls}" x="{x0 + i * cw}" y="{y0}" width="{cw - 1.4}" height="20"/>')
    for g in (0, 1, 17):
        gx = x0 + g * 6 * cw
        wdt = min(6, 105 - g * 6) * cw - 1.4
        s.append(f'<line class="ln thin" x1="{gx}" y1="{y0 + 26}" x2="{gx + wdt}" y2="{y0 + 26}"/>')
        s.append(f'<text class="lab" x="{gx + wdt / 2}" y="{y0 + 40}" text-anchor="middle">pass {g + 1}</text>')
    s.append(f'<text class="lab" x="{x0 + 10 * 6 * cw}" y="{y0 + 40}" text-anchor="middle">…</text>')
    # L1 bar (estimated)
    ly = 112
    s.append(f'<text class="bt" x="{x0}" y="{ly - 10}">The core\'s L1 (about 1.3 MB usable; split is estimated)</text>')
    parts = [
        ("K/V piece buffers", 640, "kv"),
        ("6 Q slots + running state", 300, "q"),
        ("scores, plan, misc", 230, "m"),
    ]
    scale = 700 / 1300
    px = x0
    for name, kb, cls in parts:
        wd = kb * scale
        s.append(f'<rect class="l1 {cls}" x="{px}" y="{ly}" width="{wd - 2}" height="34" rx="3"/>')
        s.append(f'<text class="lab inv" x="{px + 8}" y="{ly + 21}">{name} ~{kb} KB</text>')
        px += wd
    # timeline of passes
    ty = 210
    s.append(f'<text class="bt" x="{x0}" y="{ty - 10}">What the core does over time (UC6, 1 % kept)</text>')
    pw = 700 / 18
    for p in range(18):
        cls = "tp a" if p % 2 == 0 else "tp b"
        s.append(f'<rect class="{cls}" x="{x0 + p * pw}" y="{ty}" width="{pw - 2}" height="28" rx="2"/>')
    s.append(f'<text class="lab" x="{x0 + pw / 2}" y="{ty + 46}" text-anchor="middle">pass 1</text>')
    s.append(f'<text class="lab" x="{x0 + 17.5 * pw}" y="{ty + 46}" text-anchor="middle">pass 18</text>')
    s.append(f'<line class="ln thin" x1="{x0}" y1="{ty + 62}" x2="{x0 + pw - 2}" y2="{ty + 62}"/>')
    s.append(
        f'<text class="lab" x="{x0}" y="{ty + 80}">each pass ≈ 20.6 ms: stream all 472 K/V pieces of the 8-device ring '
        f"(≈ 43 µs each), apply them to the 6 resident Q blocks, write 6 outputs</text>"
    )
    s.append(
        f'<text class="lab" x="{x0}" y="{ty + 98}">18 passes × 20.6 ms + ~77 ms ≈ 448 ms, the measured 445 ms</text>'
    )
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- diagram 4: producer / consumers
def group_svg():
    s = [
        '<svg viewBox="0 0 760 300" role="img" aria-label="Head-group delivery: one producer core per head reads '
        "each K/V piece from DRAM and multicasts it to the consumer cores of the same head. Thirteen cores per "
        'device read their own K/V instead.">',
        arrow_defs("a4"),
    ]
    # DRAM
    s.append('<rect class="box" x="20" y="110" width="140" height="70" rx="6"/>')
    s.append('<text class="bt" x="90" y="138" text-anchor="middle">DRAM</text>')
    s.append('<text class="lab" x="90" y="158" text-anchor="middle">K, V of all 8 shards</text>')
    s.append('<text class="lab" x="90" y="172" text-anchor="middle">(after all-gather)</text>')
    # producer
    s.append('<rect class="box hot" x="250" y="110" width="160" height="70" rx="6"/>')
    s.append('<text class="bt" x="330" y="138" text-anchor="middle">Producer core</text>')
    s.append('<text class="lab" x="330" y="158" text-anchor="middle">1 per head (14/device)</text>')
    s.append('<text class="lab" x="330" y="172" text-anchor="middle">also computes its Q blocks</text>')
    s.append('<line class="ln" x1="160" y1="145" x2="248" y2="145" marker-end="url(#a4)"/>')
    s.append('<text class="lab" x="204" y="136" text-anchor="middle">reads 256 KB</text>')
    s.append('<text class="lab" x="204" y="164" text-anchor="middle">per piece</text>')
    # consumers
    for i, y in enumerate((40, 120, 200)):
        s.append(f'<rect class="box" x="540" y="{y}" width="190" height="50" rx="6"/>')
        s.append(f'<text class="bt" x="635" y="{y + 22}" text-anchor="middle">Consumer core {i + 1}</text>')
        s.append(f'<text class="lab" x="635" y="{y + 40}" text-anchor="middle">same head, other Q blocks</text>')
        s.append(f'<line class="ln" x1="410" y1="145" x2="538" y2="{y + 25}" marker-end="url(#a4)"/>')
    s.append('<text class="lab" x="470" y="112" text-anchor="middle">multicast</text>')
    s.append('<line class="ln dash" x1="540" y1="250" x2="412" y2="172" marker-end="url(#a4)"/>')
    s.append('<text class="lab" x="440" y="236">credit: "my buffer is free"</text>')
    # own-read
    s.append('<rect class="box" x="20" y="232" width="250" height="48" rx="6"/>')
    s.append('<text class="bt" x="145" y="252" text-anchor="middle">Own-read cores (13/device)</text>')
    s.append('<text class="lab" x="145" y="270" text-anchor="middle">read their own K/V, no group</text>')
    s.append('<line class="ln" x1="70" y1="180" x2="70" y2="230" marker-end="url(#a4)"/>')
    s.append("</svg>")
    return "".join(s)


def chain_svg():
    s = [
        '<svg viewBox="0 0 760 190" role="img" aria-label="The producer handles one piece at a time: read from '
        "DRAM, wait for credits, multicast, flush, then the next piece. Consumers wait for each piece and compute "
        'briefly.">'
    ]
    x0, y = 140, 30
    us = 6.0  # px per microsecond
    segs = [("read", 20.4, "f"), ("mcast + flush", 20.6, "m")]
    s.append(f'<text class="lab" x="{x0 - 12}" y="{y + 19}" text-anchor="end">producer reader</text>')
    x = x0
    for piece in range(3):
        for name, dur, cls in segs:
            wd = dur * us
            s.append(f'<rect class="seg {cls}" x="{x}" y="{y}" width="{wd - 2}" height="28" rx="2"/>')
            s.append(f'<text class="lab inv" x="{x + wd / 2}" y="{y + 18}" text-anchor="middle">{name}</text>')
            x += wd
    s.append(f'<text class="lab" x="{x + 8}" y="{y + 19}">…</text>')
    yc = y + 52
    s.append(f'<text class="lab" x="{x0 - 12}" y="{yc + 19}" text-anchor="end">consumer reader</text>')
    x = x0
    for piece in range(3):
        wd = 41 * us
        s.append(f'<rect class="seg w" x="{x}" y="{yc}" width="{wd - 2}" height="28" rx="2"/>')
        s.append(
            f'<text class="lab" x="{x + wd / 2}" y="{yc + 18}" text-anchor="middle">waiting for piece {piece + 1}</text>'
        )
        x += wd
    yt = yc + 52
    s.append(f'<text class="lab" x="{x0 - 12}" y="{yt + 19}" text-anchor="end">compute (any core)</text>')
    x = x0
    for piece in range(3):
        wd = 41 * us
        s.append(f'<rect class="seg c" x="{x + wd - 15 * us}" y="{yt}" width="{14 * us}" height="28" rx="2"/>')
        x += wd
    s.append(f'<text class="lab" x="{x0}" y="{yt + 46}">0 µs</text>')
    s.append(f'<text class="lab" x="{x0 + 41 * us}" y="{yt + 46}" text-anchor="middle">41 µs</text>')
    s.append(f'<text class="lab" x="{x0 + 82 * us}" y="{yt + 46}" text-anchor="middle">82 µs</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- core grid (logical + physical)
import json as _json

ROLES = _json.load(open(os.path.join(DATA, "grid_roles.json")))
CCL_MS = {1: 31.1, 2: 31.5, 3: 31.3, 4: 32.0, 5: 31.3, 7: 32.1, 8: 30.6, 9: 30.4}  # phys y -> NCRISC ms, device 0


def grid_svg():
    CW, CH, G, ox, oy = 92, 62, 6, 58, 40
    P = lambda v, n: v * (n + G)
    s = [
        '<svg viewBox="0 0 860 690" role="img" aria-label="The 7 by 9 SDPA worker grid on one Wormhole chip at UC6 15 s. '
        "Each of the 14 heads gets a run of 3 or 4 consecutive cores in row-major order: the first is the producer, "
        "the rest consumers. The 13 cores whose Q blocks straddle two heads read their own K/V. Column 8 runs the "
        'K/V all-gather.">',
        arrow_defs("a5"),
    ]
    for x in range(8):
        lab = f"x={x}" if x < 7 else "x=7 (CCL)"
        s.append(f'<text class="lab" x="{ox + P(x, CW) + CW / 2}" y="{oy - 12}" text-anchor="middle">{lab}</text>')
    for y in range(9):
        s.append(f'<text class="lab" x="{ox - 10}" y="{oy + P(y, CH) + CH / 2 + 4}" text-anchor="end">y={y}</text>')
    cen = {}
    for d in ROLES:
        X, Y = ox + P(d["lx"], CW), oy + P(d["ly"], CH)
        cen[d["i"]] = (X + CW / 2, Y + CH / 2)
        role = d["role"]
        cls = {"P": "gp", "C": "gc", "-": "go"}[role]
        name = {"P": "producer", "C": "consumer", "-": "own read"}[role]
        head = f"head {d['head']}" if d["head"] is not None else f"heads {d['h0']}+{d['h1']}"
        s.append(f'<rect class="gcell {cls}" x="{X}" y="{Y}" width="{CW}" height="{CH}" rx="4"/>')
        s.append(f'<text class="gt" x="{X + 8}" y="{Y + 18}">{name}</text>')
        s.append(f'<text class="gs" x="{X + 8}" y="{Y + 34}">{head} · {d["count"]} Q</text>')
        s.append(f'<text class="gs" x="{X + 8}" y="{Y + 50}">#{d["i"]} · {d["ms"]:.0f} ms</text>')
    for y in range(9):
        X, Y = ox + P(7, CW), oy + P(y, CH)
        ms = CCL_MS.get([1, 2, 3, 4, 5, 7, 8, 9, 10][y])
        s.append(f'<rect class="gcell gx" x="{X}" y="{Y}" width="{CW}" height="{CH}" rx="4"/>')
        s.append(f'<text class="gt" x="{X + 8}" y="{Y + 18}">{"all-gather" if ms else "idle"}</text>')
        if ms:
            s.append(f'<text class="gs" x="{X + 8}" y="{Y + 34}">K/V ring CCL</text>')
            s.append(f'<text class="gs" x="{X + 8}" y="{Y + 50}">{ms:.0f} ms</text>')
    # multicast arrows for two example groups: head 1 (wraps a row) and head 2 (one row)
    for h in (1, 2):
        mem = [d["i"] for d in ROLES if d["head"] == h]
        p0 = min(mem)
        for c in mem:
            if c == p0:
                continue
            (x1, y1), (x2, y2) = cen[p0], cen[c]
            if y1 == y2:
                d = f"M{x1 + 20} {y1 - 22} Q {(x1 + x2) / 2} {y1 - 44} {x2 - 4} {y2 - 24}"
            else:
                d = f"M{x1 - 10} {y1 + 26} C {x1 - 60} {y1 + 70}, {x2 + 120} {y2 - 70}, {x2 + 20} {y2 - 26}"
            s.append(f'<path class="mc" d="{d}" marker-end="url(#a5)"/>')
    s.append("</svg>")
    return "".join(s)


def die_svg():
    C, G, ox, oy = 40, 5, 56, 30
    P = C + G
    TX, TY = [1, 2, 3, 4, 6, 7, 8, 9], [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    ETH = {(x, 0) for x in (1, 2, 3, 4, 6, 7, 8, 9)} | {(x, 6) for x in (1, 2, 3, 4, 6, 7, 8, 9)}
    byphys = {tuple(d["phys"]): d for d in ROLES}
    s = [
        '<svg viewBox="0 0 760 600" role="img" aria-label="The same assignment on the physical Wormhole die: DRAM '
        "column 5 and ethernet rows 0 and 6 cut through the worker grid; the SDPA cores fill physical columns 1-4 "
        'and 6-8, the all-gather column is physical column 9, and dispatch is row 11.">'
    ]
    for x in range(10):
        s.append(f'<text class="code" x="{ox + x * P + C / 2}" y="{oy - 8}" text-anchor="middle">x={x}</text>')
    for y in range(12):
        s.append(f'<text class="code" x="{ox - 8}" y="{oy + y * P + C / 2 + 4}" text-anchor="end">y={y}</text>')
    for y in range(12):
        for x in range(10):
            X, Y = ox + x * P, oy + y * P
            lab, cls = "", "gcell gn"
            if x == 5 or (x == 0 and y in (0, 1, 5, 6, 7, 11)):
                cls, lab = "gcell gd", "DRAM"
            elif (x, y) in ETH:
                cls, lab = "gcell ge", "eth"
            elif x == 0:
                cls, lab = "gcell gn", {10: "ARC", 3: "PCIe"}.get(y, "")
            elif y == 11:
                cls, lab = "gcell gn dashc", "disp"
            elif x == 9:
                cls, lab = ("gcell gx", "CCL") if y != 10 else ("gcell gn", "")
            elif (x, y) in byphys:
                r = byphys[(x, y)]["role"]
                cls = "gcell " + {"P": "gp", "C": "gc", "-": "go"}[r]
                lab = {"P": "P", "C": "C", "-": "own"}[r] + (
                    str(byphys[(x, y)]["head"]) if byphys[(x, y)]["head"] is not None else ""
                )
            s.append(f'<rect class="{cls}" x="{X}" y="{Y}" width="{C}" height="{C}" rx="3"/>')
            if lab:
                s.append(f'<text class="gs" x="{X + C / 2}" y="{Y + C / 2 + 4}" text-anchor="middle">{lab}</text>')
    rx = ox + 10 * P + 8
    for y, t in ((0, "ethernet row"), (6, "ethernet row"), (11, "dispatch row")):
        s.append(f'<text class="lab" x="{rx}" y="{oy + y * P + C / 2 + 4}">{t}</text>')
    s.append(
        f'<text class="lab" x="{ox + 5 * P + C / 2}" y="{oy + 12 * P + 12}" text-anchor="middle">DRAM column</text>'
    )
    s.append(
        f'<text class="lab" x="{ox + 9 * P + C / 2}" y="{oy + 12 * P + 12}" text-anchor="middle">CCL column</text>'
    )
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- timing breakdown charts
GT = _json.load(open(os.path.join(DATA, "group_times.json")))


def stacked(rows, xmax, ticks, unit, aria, W=760, label_w=210, bar_h=26, gap=14, legend=None):
    """rows: (label, [(value, cls, text_or_None)], note_or_None)."""
    L, R, T = label_w, 70, 10
    pw = W - L - R
    H = T + len(rows) * (bar_h + gap) + 36
    X = lambda v: L + v / xmax * pw
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{aria}">']
    for t in ticks:
        s.append(f'<line class="grid" x1="{X(t)}" y1="{T - 4}" x2="{X(t)}" y2="{H - 30}"/>')
        s.append(
            f'<text class="lab" x="{X(t)}" y="{H - 12}" text-anchor="middle">{t}{unit if t == ticks[-1] else ""}</text>'
        )
    for i, (label, segs, note) in enumerate(rows):
        y = T + i * (bar_h + gap)
        s.append(f'<text class="lab inv" x="{L - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end">{label}</text>')
        x = 0.0
        for v, cls, txt in segs:
            s.append(
                f'<rect class="seg {cls}" x="{X(x)}" y="{y}" width="{max(v / xmax * pw - 1, 0.5)}" height="{bar_h}" rx="2"/>'
            )
            if txt and v / xmax * pw > 34:
                s.append(
                    f'<text class="lab inv" x="{X(x + v / 2)}" y="{y + bar_h / 2 + 4}" text-anchor="middle">{txt}</text>'
                )
            x += v
        if note:
            s.append(f'<text class="lab" x="{X(x) + 6}" y="{y + bar_h / 2 + 4}">{note}</text>')
    s.append("</svg>")
    return "".join(s)


def layer_svg():
    rows = [
        ("dense", [(99.9, "q2", "100"), (832.6, "c2", "ring SDPA 833")], "933 ms"),
        (
            "VSA, main's policy",
            [(112.7, "q2", "113"), (20.2, "p2", None), (448, "f2", "fixed 448"), (644.1, "c2", "attention 644")],
            "1225 ms",
        ),
        (
            "VSA, trained policy",
            [(112.6, "q2", "113"), (20.2, "p2", None), (448, "f2", "fixed 448"), (247.4, "c2", "247")],
            "828 ms",
        ),
    ]
    return stacked(
        rows,
        1300,
        [0, 250, 500, 750, 1000, 1250],
        " ms",
        "One attention layer at UC6 15 s. Dense: 100 ms of projections and norms plus 833 ms of attention. VSA: about 113 ms of projections, 20 ms prepass, a 448 ms fixed cost in the sparse op, then attention work of 644 ms (main's policy) or 247 ms (trained policy).",
    )


def step_svg():
    rows = [
        ("dense, one step", [(13.7, "q2", "13.7"), (41.6, "c2", "attention 41.6")], "55.3 s"),
        (
            "VSA main, one step",
            [(12.6, "q2", "12.6"), (1.0, "p2", None), (22.4, "f2", "fixed 22.4"), (32.2, "c2", "attention 32.2")],
            "68.2 s",
        ),
    ]
    return stacked(
        rows,
        75,
        [0, 15, 30, 45, 60, 75],
        " s",
        "One denoising step (one forward through 50 layers) at UC6 15 s: dense 55.3 s, VSA with main's policy 68.2 s, of which 22.4 s is the sparse op's fixed cost.",
    )


def e2e_svg():
    rows = [
        ("dense, whole request", [(66.0, "q3", "66"), (111.8, "q2", "112"), (333.0, "c2", "attention 333")], "510.8 s"),
        (
            "VSA main, whole request",
            [
                (58.8, "q3", "59"),
                (103.4, "q2", "103"),
                (8.1, "p2", None),
                (179.2, "f2", "fixed 179"),
                (257.6, "c2", "attention 258"),
            ],
            "607.2 s",
        ),
    ]
    return stacked(
        rows,
        650,
        [0, 100, 200, 300, 400, 500, 600],
        " s",
        "The whole UC6 15 s request: dense 510.8 s, VSA with main's policy 607.2 s. In the VSA request, 179 s is the sparse op's fixed cost, more than the 96 s VSA loses by.",
    )


def op_svg():
    rows = [
        ("1 % kept (floor)", [(77, "q2", "77"), (371, "f2", "18 passes × 20.6 ms = 371")], "≈ 445 ms"),
        (
            "trained policy, 29 % kept",
            [(77, "q2", None), (371, "f2", "delivery floor"), (247, "c2", "+ attention 247")],
            "695 ms",
        ),
        (
            "main's policy, 81 % kept",
            [(77, "q2", None), (371, "f2", "delivery floor"), (644, "c2", "+ attention 644")],
            "1092 ms",
        ),
    ]
    return stacked(
        rows,
        1300,
        [0, 250, 500, 750, 1000, 1250],
        " ms",
        "The sparse op at UC6 split into a fixed 77 ms, 371 ms of K/V delivery over 18 passes, and attention work that grows with the kept fraction.",
    )


def group_svg_bars():
    order = sorted(GT.items(), key=lambda kv: -kv[1]["kernel"])
    rows = []
    for h, g in order:
        rest = g["kernel"] - g["fetch"] - g["credit"]
        lab = f"head {h}" + (" (wraps)" if g["wrap"] else "") + f" · {g['n']} cores"
        rows.append(
            (
                lab,
                [(g["fetch"], "f2", f"DRAM {g['fetch']:.0f}"), (rest, "m2", f"other {rest:.0f}")],
                f"{g['kernel']:.0f} ms",
            )
        )
    rows.append(("own-read cores (13)", [(125, "q2", "125–176")], "no group"))
    return stacked(
        rows,
        460,
        [0, 100, 200, 300, 400],
        " ms",
        "Producer reader time per head group on device 0, split into DRAM fetch and everything else. Fetch is 156-205 ms for every group; the rest ranges from 122 ms to 268 ms and is largest for groups that wrap onto a second row.",
        label_w=230,
        bar_h=20,
        gap=8,
    )


# ---------------------------------------------------------------- chart: time vs passes
def pass_chart():
    W, H, L, R, T, B = 640, 300, 64, 24, 20, 48
    pw, ph = W - L - R, H - T - B
    xmax, ymax = 60, 1300
    X = lambda v: L + v / xmax * pw
    Y = lambda v: T + ph - v / ymax * ph
    s = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Sparse op time at UC6 1 percent kept against the number '
        "of Q passes: 445 ms at the default 18 passes, 633 ms at 27, 1169 ms at 53. A straight line of 77 ms plus "
        '20.6 ms per pass fits all three.">'
    ]
    for v in (0, 300, 600, 900, 1200):
        s.append(f'<line class="grid" x1="{L}" y1="{Y(v)}" x2="{W - R}" y2="{Y(v)}"/>')
        s.append(f'<text class="lab" x="{L - 8}" y="{Y(v) + 4}" text-anchor="end">{v}</text>')
    for v in (0, 10, 20, 30, 40, 50, 60):
        s.append(f'<text class="lab" x="{X(v)}" y="{H - B + 18}" text-anchor="middle">{v}</text>')
    s.append(f'<text class="lab" x="{L + pw / 2}" y="{H - 8}" text-anchor="middle">Q passes per core</text>')
    s.append(
        f'<text class="lab" transform="translate(14,{T + ph / 2}) rotate(-90)" text-anchor="middle">op time, ms</text>'
    )
    s.append(f'<line class="fit" x1="{X(0)}" y1="{Y(77)}" x2="{X(58)}" y2="{Y(77 + 20.6 * 58)}"/>')
    pts = [(18, 445, "default (6 Q blocks/pass)"), (27, 633, "4 Q blocks/pass"), (53, 1169, "2 Q blocks/pass")]
    for x, y, name in pts:
        s.append(f'<circle class="pt" cx="{X(x)}" cy="{Y(y)}" r="5"/>')
        s.append(f'<text class="lab" x="{X(x) + 10}" y="{Y(y) + 16}">{y} ms · {name}</text>')
    s.append(f'<text class="lab acc" x="{X(30)}" y="{Y(77 + 20.6 * 30) - 30}">77 ms + 20.6 ms per pass</text>')
    s.append("</svg>")
    return "".join(s)


CSS = """
:root{
  /* Layout: single reading column, wide figures in their own scroll boxes, code map as a table at the end */
  --bg:#f6f7f9; --panel:#ffffff; --fg:#1b2129; --muted:#5b6573; --line:#d6dbe2;
  --accent:#1f6f8b; --accent-soft:#d9ecf2; --hot:#b4560f; --hot-soft:#fbe6d3; --qa:#1f6f8b; --qb:#7fb3c6; --ccl:#6a55b8; --ccl-soft:#e6e1f6;
  --font-body:"IBM Plex Sans",system-ui,sans-serif; --font-head:"Space Grotesk","IBM Plex Sans",sans-serif;
  --font-mono:"IBM Plex Mono",ui-monospace,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#12161b; --panel:#1a2027; --fg:#e3e7ec; --muted:#9aa4b1; --line:#2f3842;
  --accent:#5fb3cf; --accent-soft:#1d3640; --hot:#f0a060; --hot-soft:#3d2a1a; --qa:#5fb3cf; --qb:#2f6276; --ccl:#a593ea; --ccl-soft:#2c2647; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#12161b; --panel:#1a2027; --fg:#e3e7ec; --muted:#9aa4b1; --line:#2f3842;
  --accent:#5fb3cf; --accent-soft:#1d3640; --hot:#f0a060; --hot-soft:#3d2a1a; --qa:#5fb3cf; --qb:#2f6276; --ccl:#a593ea; --ccl-soft:#2c2647; color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.6 var(--font-body)}
.wrap{max-width:860px;margin:0 auto;padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{font-family:var(--font-head);line-height:1.25;text-wrap:balance}
h1{font-size:30px;margin:0 0 8px}
h2{font-size:21px;margin:44px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:24px 0 6px}
p,li{max-width:68ch}
.sub{color:var(--muted);margin:0 0 20px}
code,.mono{font-family:var(--font-mono);font-size:13px}
p code,li code,td code{background:var(--accent-soft);padding:1px 5px;border-radius:3px}
.answer{background:var(--hot-soft);border-left:4px solid var(--hot);padding:14px 18px;border-radius:4px;margin:18px 0}
.answer p{margin:6px 0}
figure{margin:18px 0;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px}
figure .scroll{overflow-x:auto}
figure svg{display:block;width:100%;min-width:560px;height:auto;color:var(--fg)}
figcaption{color:var(--muted);font-size:13px;margin-top:8px;max-width:none}
svg text{font-family:var(--font-body);font-size:12px;fill:currentColor}
svg .bt{font-weight:600;font-size:13px}
svg .code{font-family:var(--font-mono);font-size:11px;fill:var(--muted)}
svg .lab{fill:var(--muted)}
svg .lab.inv{fill:var(--fg);font-weight:500}
svg .lab.acc{fill:var(--hot);font-weight:600}
svg .box{fill:var(--panel);stroke:var(--line);stroke-width:1.5}
svg .box.hot{fill:var(--hot-soft);stroke:var(--hot)}
svg .ln{stroke:currentColor;stroke-width:1.4;fill:none}
svg .ln.thin{stroke:var(--muted);stroke-width:1}
svg .dash{stroke-dasharray:5 4}
svg .piece{fill:var(--accent-soft);stroke:var(--accent)}
svg .cell{fill:var(--bg);stroke:var(--line)}
svg .cell.on{fill:var(--accent);stroke:var(--accent)}
svg .qb.a{fill:var(--qa)} svg .qb.b{fill:var(--qb)}
svg .l1.kv{fill:var(--hot-soft);stroke:var(--hot)} svg .l1.q{fill:var(--accent-soft);stroke:var(--accent)} svg .l1.m{fill:var(--bg);stroke:var(--line)}
svg .tp.a{fill:var(--qa)} svg .tp.b{fill:var(--qb)}
svg .seg.f{fill:var(--hot-soft);stroke:var(--hot)} svg .seg.m{fill:var(--accent-soft);stroke:var(--accent)}
svg .seg.w{fill:var(--bg);stroke:var(--line);stroke-dasharray:4 3} svg .seg.c{fill:var(--accent);stroke:var(--accent)}
svg .grid{stroke:var(--line);stroke-width:1}
svg .fit{stroke:var(--hot);stroke-width:2;stroke-dasharray:6 4}
svg .pt{fill:var(--accent);stroke:var(--panel);stroke-width:2}
.tbl{overflow-x:auto;margin:14px 0}
table{border-collapse:collapse;font-size:14px;min-width:100%}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;font-size:12px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
tr.hot td{background:var(--hot-soft)}
dl.terms{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;margin:14px 0}
dl.terms dt{font-weight:600}
dl.terms dd{margin:0;color:var(--fg)}
@media (max-width:560px){dl.terms{grid-template-columns:1fr} dl.terms dd{margin-bottom:8px}}
.note{color:var(--muted);font-size:13px}

svg .gcell{stroke-width:1.5}
svg .gp{fill:var(--hot-soft);stroke:var(--hot);stroke-width:2.2}
svg .gc{fill:var(--accent-soft);stroke:var(--accent)}
svg .go{fill:var(--panel);stroke:var(--muted);stroke-dasharray:4 3}
svg .gx{fill:var(--ccl-soft);stroke:var(--ccl)}
svg .gd{fill:var(--bg);stroke:var(--muted)}
svg .ge{fill:var(--bg);stroke:var(--line)}
svg .gn{fill:var(--bg);stroke:var(--line)}
svg .dashc{stroke-dasharray:3 3}
svg .gt{font-weight:600;font-size:12px}
svg .gs{font-size:10.5px;fill:var(--muted)}
svg .mc{fill:none;stroke:var(--hot);stroke-width:2}

svg .seg.q2{fill:var(--bg);stroke:var(--muted)}
svg .seg.q3{fill:var(--line);stroke:var(--muted)}
svg .seg.c2{fill:var(--accent-soft);stroke:var(--accent)}
svg .seg.p2{fill:var(--ccl-soft);stroke:var(--ccl)}
svg .seg.f2{fill:var(--hot-soft);stroke:var(--hot)}
svg .seg.m2{fill:var(--hot-soft);stroke:var(--hot);stroke-dasharray:4 3}
.legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px;color:var(--muted);margin:0 0 10px}
.legend span{display:inline-flex;align-items:center;gap:7px}
.sw{width:14px;height:14px;border-radius:3px;border:1.5px solid var(--line);display:inline-block}
"""


def table(head, rows, hot_rows=()):
    h = "".join(f"<th>{c}</th>" for c in head)
    body = []
    for i, r in enumerate(rows):
        cells = "".join(
            f'<td class="num">{c}</td>'
            if isinstance(c, (int, float)) or (isinstance(c, str) and c[:1].isdigit())
            else f"<td>{c}</td>"
            for c in r
        )
        body.append(f'<tr class="{"hot" if i in hot_rows else ""}">{cells}</tr>')
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def fig(svg, cap):
    return f'<figure><div class="scroll">{svg}</div><figcaption>{cap}</figcaption></figure>'


K = "ttnn/cpp/ttnn/operations/transformer/sdpa/device"
M = "models/tt_dit"

html = f"""<title>VSA Floor on Wormhole</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<h1>Why VSA can't beat dense attention on the Wormhole 4x8</h1>
<p class="sub">MiniMax-H3 FastH3 Omni, ref2va UC6 15 s (240640-row rung, 8-way sequence parallel, 30080 rows per device).
Measured on the WH Galaxy, 2026-12-01, branch <code>jameslee/vsa_wh_fixes</code> (4bd9eb56717a). Line numbers refer to that branch.</p>

<div class="answer">
<p><strong>Short answer.</strong> The sparse attention kernel spends most of its time moving K and V around inside each chip,
not doing attention. Each core can hold only about 6 of its ~105 query blocks at once, so it works through them in
18 rounds ("passes"). Every pass re-reads the entire K and V of the sequence, and one core per head does that reading for its
group, one piece at a time. That costs about 445 ms even when the kernel keeps only 1 % of the attention, while dense attention
takes 833 ms for 100 %.</p>
</div>

<h2>1. How VSA runs in one attention layer</h2>
<p>Dense attention computes every query against every key. VSA (video sparse attention) splits the sequence into
64-token tiles and, for each query tile, computes exact attention against only a few chosen key tiles. A cheap
"coarse" attention over pooled tiles approximates the rest, and a learned gate mixes the two.</p>
{fig(flow_svg(), "The five stages of the VSA path. Only the highlighted stage is the subject of this page; the prepass costs 8–20 ms and the gate a few ms.")}
<dl class="terms">
<dt>Geometry</dt><dd>Built once per request on the host. Decides, per 64-token tile, whether it is a <em>dense row</em> (attends everything; main's policy does this for every prefix tile, including reference videos) or a <em>top-k candidate</em> (target video, and reference videos under the trained <code>p2_multi_region</code> policy).</dd>
<dt>Prepass</dt><dd>On device, per layer. Averages each tile into one token, runs attention between those averages (giving <code>coarse_out</code>), and keeps the top 10 % of key tiles per query tile (sparsity 0.9). Output: <code>block_mask</code>, one bit per (query tile, key tile).</dd>
<dt>Sparse ring SDPA</dt><dd>The fine attention: exact softmax attention for every kept (query tile, key tile) pair. K and V are spread over 8 devices (sequence parallel), so they are first gathered around the ring.</dd>
<dt>Gate</dt><dd><code>out = fine + gate(x) × coarse_out</code>, then the output projection.</dd>
</dl>

<h2>2. The vocabulary inside the kernel</h2>
{fig(mask_svg(), "Toy version of the block mask. At UC6 each device holds 470 Q blocks per head × 14 heads, against 3840 key blocks of the full sequence. The kernel never streams single blocks; it streams whole pieces.")}
<dl class="terms">
<dt>Q block</dt><dd>64 query rows of one head. One row of the mask. The kernel's unit of work. At UC6: 470 per head per device, 14 heads per device, so about 6580 per device, spread over 63 worker cores: <strong>~105 per core</strong>.</dd>
<dt>K block</dt><dd>64 keys. One column of the mask.</dd>
<dt>Piece</dt><dd>8 consecutive K blocks (512 keys) of one head: 128 KB of K plus 128 KB of V in bf16. The unit the reader moves. 59 per device shard, <strong>472 per head</strong> over the 8-device ring.</dd>
<dt>Resident slot</dt><dd>Room in a core's L1 for one Q block plus its running softmax state (max, sum, output accumulator) while K/V pieces stream past it.</dd>
<dt>Pass</dt><dd>One round in which a core loads a batch of its Q blocks into its slots, streams <em>every</em> piece of the ring past them, then writes their outputs. A core with more Q blocks than slots needs several passes.</dd>
<dt>Head group</dt><dd>The cores whose Q blocks belong to the same head. They need exactly the same K/V pieces, so they share them.</dd>
<dt>Producer / consumer</dt><dd>In each head group one core (the producer) reads each piece from DRAM and multicasts it into the other group members' L1 (the consumers). Consumers send the producer a credit when their buffer is free.</dd>
</dl>

<h2>3. What a pass is, and why there are 18</h2>
{fig(pass_svg(), "One worker core at UC6. The pass count comes from L1 capacity: the K/V piece buffers are large at 512-key pieces, leaving room for about 6 resident Q blocks. 105 ÷ 6 rounds up to 18 passes. The L1 split is my estimate from the CB layout code; the 6-slot / 18-pass figure is inferred from the measurement in section 5.")}
<p>The piece size is not free to shrink: <code>vsa_k_chunk_size</code> picks the smallest piece that keeps a shard to at most 64 pieces (the kernel records which pieces a head group needs as a 64-entry bitmap, held in two 32-bit words, <code>union_lo</code> and <code>union_hi</code>, in each plan record). At 30080 rows per device that forces 512-key pieces, and the K/V buffers for 512-key pieces crowd out the Q slots. At small sequences (8160 rows per device) a core holds ~28 Q blocks with 256-key pieces, which can fit in one pass (32 slots at most).</p>

<h2>4. Producers and consumers</h2>
{fig(group_svg(), "Head-group delivery on one device. Per device: 14 producers, 36 consumers, 13 cores that read their own K/V (counts from the device profile).")}
<p>The producer handles one piece at a time, with nothing overlapping between pieces:
read K and V from DRAM and wait for the read to finish, wait for every consumer's credit, multicast K and V, wait for the
multicast to finish, move on. Consumers can only wait.</p>
{fig(chain_svg(), "Per-piece timeline at UC6, 1 % kept, from the measured totals divided by 18 passes × 472 pieces. Compute per piece is short, so the cores mostly wait for the producer.")}

<h3>Where the groups sit on the chip</h3>
<p>The sparse op runs on a 7 × 9 grid of worker cores; the eighth column is left to the all-gather that brings K and V in from the
other 7 devices. The factory numbers the 63 cores row by row (<code>#0</code> top left, <code>#6</code> top right, <code>#7</code> next row) and
hands each one the next 104 or 105 Q blocks of a flat list in which head 0's 470 blocks come first, then head 1's, and so on.
A head therefore lands on 3 or 4 consecutive cores, sometimes wrapping to the next row. Those cores are its group, and the
lowest-numbered one is the producer. A core whose 104–105 blocks straddle two heads can't join either group, so it reads its own K/V:
with 14 heads there are 13 boundaries and 13 such cores per device.</p>
<div class="legend">
<span><i class="sw" style="background:var(--hot-soft);border-color:var(--hot)"></i>producer (14)</span>
<span><i class="sw" style="background:var(--accent-soft);border-color:var(--accent)"></i>consumer (36)</span>
<span><i class="sw" style="background:var(--panel);border-color:var(--muted);border-style:dashed"></i>own read: Q blocks of two heads (13)</span>
<span><i class="sw" style="background:var(--ccl-soft);border-color:var(--ccl)"></i>all-gather (CCL)</span>
<span>amber arrows: multicast of every piece, drawn for heads 1 and 2</span>
</div>
{fig(grid_svg(), "Logical worker coordinates on device 0 at UC6 15 s. Each cell: role, head, Q blocks held, core number in the factory's order, and kernel time from the device profile. Roles computed from the factory's assignment rules agree with the profiled roles on all 63 cores. A group finishes together because its consumers move at the producer's pace; the slowest group (head 1, 439 ms) sets the op time. The own-read cores finish in 125–176 ms.")}
<p>Multicast on the NOC goes to rectangles, so the producer sends one multicast per run of consecutive cores on a row: head 2's group
(one row) needs one, head 1's group (it wraps from row 0 to row 1) needs two.</p>
<p>Group finish times on device 0 hint that wrapping costs something. The five groups that wrap onto a second row finish at 439, 417, 396, 355 and 354 ms (heads 1, 4, 12, 6, 9). The nine single-row groups finish between 292 and 353 ms. That is one device and one run, so treat it as a lead rather than a result: the second multicast per piece, or the longer NOC route to the next row, may stretch the producer's per-piece chain.</p>
{fig(die_svg(), "The same assignment on the physical die in NOC0 coordinates: P = producer, C = consumer, number = head. DRAM column 5 and ethernet rows 0 and 6 sit between worker columns and rows; they are gaps in the drawing, not in logical adjacency.")}

<h2>5. The measurements</h2>
<h3>The floor does not depend on how much attention is kept</h3>
<p>Sparse op only, nothing exempt, random Q/K/V, traced median (<code>test_scratch_vsa_floor.py</code>):</p>
{table(["rows per device", "piece (keys)", "1 % kept, ms", "0.1 % kept, ms", "K/V all-gather alone, ms"],
       [["8160", "256", "22.0", "21.0", "6.5"], ["13312", "256", "48.2", "44.8", "10.4"], ["18464", "320", "97.3", "88.7", "14.3"],
        ["25568", "448", "253.6", "226.2", "19.6"], ["30080 (UC6)", "512", "446.7", "395.2", "23.1"]], hot_rows=(4,))}
<p>Keeping 10× fewer blocks saves 12 %. The ring all-gather that brings K/V to each device is 23 ms. Neither explains 445 ms.</p>

<h3>The floor is proportional to the number of passes</h3>
<p>Forcing fewer Q blocks per pass (<code>q_blocks_per_pass</code>), UC6, 1 % kept:</p>
{fig(pass_chart(), "Default and forced 8 or 6 Q blocks per pass all give 445 ms, so the default is about 6 per pass (18 passes). Each extra pass costs 20.6 ms: one more trip of all 472 pieces past the core.")}

<h3>Where each core's time goes</h3>
<p>Device profiler with accumulating zones around the waits (<code>TT_METAL_PROFILER_SUM=1</code>), one traced run, all 32 devices:</p>
{table(["core role", "cores", "kernel time, median / max", "reader time"],
       [["producer", "448", "349 / 439 ms", "173 ms reading K/V from DRAM; 0.3 ms waiting for consumer credits"],
        ["consumer", "1152", "353 / 439 ms", "309 ms waiting for the producer's multicast; 0 ms waiting for buffer space"],
        ["own-read", "416", "143 / 177 ms", "reads its own K/V"]], hot_rows=(0, 1))}
<p>Producers never wait on consumers and consumers never wait on their own compute, so compute is not what is slow: the producer's
serial read → multicast chain is. The op ends when its slowest core ends (439 ms). The compute threads are busy about
100–160 ms per core even at 1 % kept; that is the next floor once delivery is fixed.</p>

<h3>Putting UC6 together</h3>
{table(["attention kernel at UC6 15 s", "kept work", "time"],
       [["dense ring SDPA, 256-row Q chunks (what dense runs)", "1.00", "833 ms"],
        ["sparse, main's policy (reference videos dense)", "0.81", "1092 ms"],
        ["sparse, trained policy (reference videos sparse)", "0.29", "695 ms"],
        ["sparse, nothing exempt, 1 % kept (the floor)", "0.01", "445 ms"]])}
<p>Roughly, sparse time ≈ 440 ms of delivery floor + 0.8 × (dense time × kept fraction). Main's policy keeps 81 % of the work,
so it adds ~650 ms of attention on top of the floor and loses to dense. The trained policy keeps 29 % and wins by 17 %.</p>

<h2>6. Timing breakdown</h2>
<p>From the outside in: one attention layer, then the sparse op, then each core inside the op. All UC6 15 s, traced medians unless noted.</p>

<h3>Where the fixed cost sits, from one layer to the whole request</h3>
<p>The sparse op's fixed cost (the 448 ms it takes even at 1 % kept: 77 ms of setup plus 18 passes of K/V delivery) is drawn as its own
segment. Everything to its right is attention work that grows with the kept fraction.</p>
<div class="legend">
<span><i class="sw" style="background:var(--line);border-color:var(--muted)"></i>outside denoising (encoders, VAE decode, host)</span>
<span><i class="sw" style="background:var(--bg);border-color:var(--muted)"></i>rest of the transformer (projections, norms, RoPE, FF, gate)</span>
<span><i class="sw" style="background:var(--ccl-soft);border-color:var(--ccl)"></i>VSA prepass</span>
<span><i class="sw" style="background:var(--hot-soft);border-color:var(--hot)"></i>sparse op fixed cost</span>
<span><i class="sw" style="background:var(--accent-soft);border-color:var(--accent)"></i>attention work (dense op, or sparse op above its floor)</span>
</div>
{fig(layer_svg(), "One attention layer. Dense and main's policy are measured piece by piece; the trained-policy total (828 ms) and sparse op (695 ms) come from separate runs with the same 20 ms prepass assumed. The fixed segment is the 1 %-kept floor; the attention segment is the rest of the sparse op.")}{fig(step_svg(), "One denoising step: a forward through all 50 layers. Step totals are measured (campaign logs, steady-state ms/step). The split is the layer numbers above × 50 layers, with the rest of the step as the remainder. Modeled VSA penalty: 50 × 292 ms = 14.6 s per step; measured: 12.9 s.")}{fig(e2e_svg(), "The whole request: 8 forwards plus encoders and decode. Totals are the campaign's X-Generation-Time medians (dense Oct 30, VSA Nov 25); outside-denoising is total minus the logged denoise time. Inside denoising the split is modeled as in the step chart. The fixed cost, 8 × 50 × 448 ms = 179 s, is larger than the 96 s by which VSA loses.")}
<p>Read the bottom chart this way: dense spends about 333 s in attention. VSA with main's policy spends 179 s before it computes any
attention, then 258 s on the attention it keeps, so it ends up behind. Removing the fixed cost entirely would put this request at
about 428 s, 16 % faster than dense, even with main's policy. The campaign build (Nov 25) and the kernel measurements (Dec 1, this branch)
differ slightly, which is why the model and the measured step gap disagree by 1.7 s.</p>

<h3>Inside the sparse op</h3>
<div class="legend">
<span><i class="sw" style="background:var(--bg);border-color:var(--muted)"></i>fixed (setup, ring sync, first Q loads, output)</span>
<span><i class="sw" style="background:var(--hot-soft);border-color:var(--hot)"></i>K/V delivery, 18 passes</span>
<span><i class="sw" style="background:var(--accent-soft);border-color:var(--accent)"></i>attention work above the floor</span>
</div>
{fig(op_svg(), "The 77 ms and 20.6 ms per pass come from the forced-pass sweep (section 5). The attention segment is each run's time minus the 1 %-kept floor, so it is a model, not a separate measurement.")}
<p>Per K/V piece on a producer: about 20 µs reading 256 KB from DRAM, then about 21 µs for the credit check, multicast, flush and the
reader's per-piece bookkeeping (the profile did not separate these). 18 passes × 472 pieces × ~41 µs ≈ 350 ms per producer.</p>

<h3>Per core, across all 32 devices</h3>
{table(['core role', 'cores', 'kernel time (median)', 'reader: waiting or reading K/V', 'reader: everything else', 'compute: inside attention steps'], [['producer', '448', '349 ms', '173 ms DRAM fetch · 0.3 ms waiting for credits', '~176 ms multicast, flush, bookkeeping', '124 ms'], ['consumer', '1152', '353 ms', '309 ms waiting for the multicast', '~44 ms', '123 ms'], ['own-read', '416', '143 ms', 'not instrumented', '', '92 ms']], hot_rows=(0, 1))}
<p class="note">The compute column is time spent inside the attention steps. On group cores it grows with the core's total time (about 35 % of it on
every one), so it includes stalls inside a step and is an upper bound on the attention math, not the math itself.</p>

<h3>Per head group, device 0</h3>
<div class="legend">
<span><i class="sw" style="background:var(--hot-soft);border-color:var(--hot)"></i>producer: DRAM fetch of K/V</span>
<span><i class="sw" style="background:var(--hot-soft);border-color:var(--hot);border-style:dashed"></i>producer: everything else (multicast, flush, bookkeeping)</span>
<span><i class="sw" style="background:var(--bg);border-color:var(--muted)"></i>own-read cores, whole kernel</span>
</div>
{fig(group_svg_bars(), "Each group's producer, slowest first; its consumers finish within 0.1 ms of it. DRAM fetch is about the same for every group (156–205 ms). The spread comes from the rest of the producer's per-piece chain, 122 ms for head 13 against 268 ms for head 1, and the three slowest groups all wrap onto a second row. One device, one run.")}

<h2>7. What could lower the floor</h2>
<p class="note">Ideas only; none of these has been tried.</p>
<ul>
<li><strong>Fewer passes.</strong> Shrink the K/V piece buffers (2 pieces deep instead of 3) or the per-slot state so more Q blocks fit. Lifting the 64-pieces-per-shard limit would allow smaller pieces at long sequences.</li>
<li><strong>Overlap the producer.</strong> Read piece p+1 from DRAM while piece p is being multicast, instead of finishing each step first.</li>
<li><strong>Spread the reading.</strong> The 13 own-read cores per device finish in ~143 ms against ~350 ms for group cores, though they may also hold fewer Q blocks; worth a controlled test.</li>
<li><strong>Skip unneeded pieces per pass.</strong> At low keep rates a pass's 6 Q blocks need only a fraction of the pieces, but the head group streams the union over all its members.</li>
</ul>

<h2>8. Code map</h2>
{table(["what", "where"],
       [["Request → tile geometry (which tiles are dense rows / candidates)", f"<code>{M}/pipelines/minimax_h3/pipeline_minimax_h3.py:1849</code> <code>_vsa_geometry</code>, <code>{M}/pipelines/minimax_h3/vsa_geometry.py:230</code> <code>build_vsa_geometry</code>"],
        ["Prepass: pooling, coarse attention, top-k, block_mask", f"<code>{M}/models/transformers/minimax_h3/vsa_prepass.py:77</code> <code>VSAPrepass</code> → <code>{M}/layers/block_topk_routing.py</code>"],
        ["VSA branch of the attention layer", f"<code>{M}/models/transformers/minimax_h3/attention_minimax_h3.py:690</code>"],
        ["Sparse op call and its program config (q64, piece size)", f"<code>attention_minimax_h3.py:555</code> <code>_sparse_attention</code>, <code>:545</code> <code>_vsa_program_config</code>, <code>:42</code> <code>vsa_k_chunk_size</code>"],
        ["Gate and sum", "<code>attention_minimax_h3.py:770</code>"],
        ["Worker grid 7 × 9, last column left to the all-gather", "<code>attention_minimax_h3.py:238</code> <code>sdpa_worker_grid</code>, <code>:583</code> <code>ccl_core_grid_offset</code>"],
        ["Q blocks split over cores in row-major order", "<code>sparse_ring_sdpa_program_factory.cpp:1373</code>"],
        ["Head groups: members, producer = lowest core, multicast rectangles", "<code>sparse_ring_sdpa_program_factory.cpp:1591</code>, <code>:1615</code>"],
        ["Max slots per pass (32)", f"<code>{K}/sparse_ring_sdpa_program_factory.cpp:91</code>"],
        ["Group delivery on, K/V buffer depth (3 pieces, or 2 when that saves a pass)", "<code>sparse_ring_sdpa_program_factory.cpp:610</code>, <code>:618</code>"],
        ["L1 buffers per slot and for K/V", "<code>sparse_ring_sdpa_program_factory.cpp:1096</code> (Q), <code>:1097</code> (K), <code>:1114</code> (output state)"],
        ["Pass count from L1 fit", "<code>sparse_ring_sdpa_program_factory.cpp:1172</code> <code>passes_for</code>, <code>:1205</code>"],
        ["Reader: pass loop, ring loop", f"<code>{K}/kernels/dataflow/sparse_ring_reader.cpp:514</code>, <code>:521</code>"],
        ["Reader: consumer waits for a piece", "<code>sparse_ring_reader.cpp:895</code>"],
        ["Reader: producer reads K/V, waits for credits, multicasts, flushes", "<code>sparse_ring_reader.cpp:904</code>, <code>:919</code>, <code>:931</code>, <code>:944</code>, <code>:963</code>"],
        ["DRAM read helper (blocks until the read lands)", f"<code>{K}/kernels/dataflow/dataflow_common.hpp:1488</code> <code>fetch_block</code>"],
        ["Compute: pass loop", f"<code>{K}/kernels/compute/sparse_ring_sdpa.cpp:158</code>"],
        ["Compute: per ring iteration, per piece, per step", f"<code>{K}/kernels/compute/sparse_ring_streaming.hpp:1090</code> <code>sdpa_ring_resident</code>, <code>:1393</code> <code>step_pieces</code>, <code>:1301</code> step kernel"],
        ])}
<p class="note">Test harnesses (untracked scratch): <code>{M}/tests/models/minimax_h3/test_scratch_vsa_uc6_kernels.py</code>, <code>test_scratch_vsa_floor.py</code>, <code>test_scratch_vsa_ref_policy.py</code>.
Raw logs, the profiler patch and the profile: <code>~/h3_wormhole_results/vsa_wh_fixes_2026-11-30/</code>.</p>
<h2>9. Blackhole template</h2>
<p>The same analysis, set up for one Blackhole Galaxy (4 × 8, 32 chips), the same mesh and TP 4 / SP 8 split as the Wormhole run, so the two
are apples to apples. Multi-Galaxy Blackhole meshes are out of scope. The Wormhole column is what this page measured; the Blackhole columns are
blank until someone reruns the steps in the handoff file
(<code>~/h3_wormhole_results/vsa_wh_fixes_2026-11-30/HANDOFF_VSA_TIMINGS.md</code>). Fill every cell from a measurement; leave
"—" where a run was not done.</p>

<h3>What differs on Blackhole, from the code</h3>
<ul>
<li><strong>Grid.</strong> The compute grid is 12 × 10 against Wormhole's 8 × 9. The model leaves the last column to the all-gather
(<code>attention_minimax_h3.py:238</code>), so the sparse op gets 11 × 10 = 110 worker cores instead of 63.</li>
<li><strong>Mesh.</strong> One Galaxy on both arches: 4 × 8, TP 4 / SP 8. Blackhole runs it with 2 links and an 8 KB fabric payload
(<code>tests/models/minimax_h3/common.py:175</code>); Wormhole with 4 links and 4 KB.</li>
<li><strong>Dense baseline.</strong> "Dense" is <code>ring_joint_scaled_dot_product_attention</code> on both arches. At SP 8 that is
also the model's own dense path: the Blackhole <code>exp_ring_joint_scaled_dot_product_attention</code> route only turns on at SP 32
(<code>attention_minimax_h3.py:283</code>), so nothing needs switching off.</li>
<li><strong>Load balancing.</strong> Blackhole balances Q blocks across devices; Wormhole only within each device, because the
cross-device exchange does not fit WH's 16 KB NCRISC instruction RAM (<code>sparse_ring_sdpa_program_factory.cpp:349</code>).</li>
<li><strong>L1.</strong> Wormhole reserves 8 KB of L1 for the compute kernel's tables; Blackhole keeps them on the stack
(<code>sparse_ring_sdpa_program_factory.cpp:1156</code>), so slightly more is left for resident Q blocks.</li>
<li><strong>Profiler risk.</strong> The stack limits that forced the mock-compile check are Wormhole's; the check is cheap, so run it
anyway (with a Blackhole mock cluster descriptor).</li>
</ul>

<h3>What the numbers predict (unverified)</h3>
<p class="note">Arithmetic from the factory's rules, not measurements. They are here so the rerun can confirm or refute them.</p>
<ul>
<li><strong>4 × 8, UC6 15 s.</strong> Same 30080 rows per device and 512-key pieces as Wormhole, but 6580 Q blocks over 110 cores,
about 60 per core. The pass count is 60 ÷ slots, likely several times fewer passes than Wormhole's 18.</li>
</ul>

<h3>Results to fill in</h3>
{table(['measurement', 'WH 4×8 (measured)', 'BH 4×8', 'how'], [
['links / fabric payload', '4 / 4 KB', '—', 'test parameters'],
['sparse op worker grid', '7 × 9 = 63', '—', 'model sdpa_worker_grid'],
['rows per device at UC6 15 s (rung 240640)', '30080', '—', 'rung ÷ SP'],
['Q blocks per core (max)', '105', '—', 'core_roles.py'],
['K/V piece (keys)', '512', '—', 'vsa_k_chunk_size'],
['resident Q blocks per pass / passes', '6 / 18 (inferred)', '—', 'q_blocks_per_pass sweep'],
['producers / consumers / own-read cores per device', '14 / 36 / 13', '—', 'profile + core_roles.py'],
['dense ring-joint SDPA op, module default chunks (same kernel on both arches)', '833 ms', '—', 'uc6 kernels test, dense variant'],
['sparse op, main policy s0.9', '1092 ms', '—', 'uc6 kernels test'],
['sparse op, trained policy s0.9', '695 ms', '—', 'uc6 kernels test'],
['sparse op floor, 1 % kept', '445 ms', '—', 'uc6 kernels test sparse_all_s0.99'],
['sparse op, 0.1 % kept', '395 ms', '—', 'floor test'],
['K/V all-gather alone', '23 ms', '—', 'floor test allgather_kv'],
['fixed part + per-pass cost', '77 ms + 20.6 ms', '—', 'q_blocks_per_pass sweep fit'],
['producer: DRAM fetch / kernel (median)', '173 / 349 ms', '—', 'sum-zone profile'],
['consumer: multicast wait / kernel (median)', '309 / 353 ms', '—', 'sum-zone profile'],
['own-read kernel (median)', '143 ms', '—', 'sum-zone profile'],
['slowest group (head, wraps?)', 'head 1, 439 ms, wraps', '—', 'analyze_sum_profile.py --roles'],
['attention layer: dense / VSA main / VSA trained', '933 / 1225 / 828 ms', '—', 'ref-policy test'],
['denoise step: dense / VSA main', '55.3 / 68.2 s', '—', 'campaign "denoise breakdown" log line'],
['request: dense / VSA main', '510.8 / 607.2 s', '—', 'campaign X-Generation-Time'],
['fixed cost per request (8 × 50 × floor)', '179 s', '—', 'derived'],
])}
<p>Redraw the section 4 grid and section 6 charts from the Blackhole numbers: <code>scripts/build_vsa_page.py</code> in the results
folder builds this page and reads its grid and group data from JSON files the analysis scripts write.</p>

</div>
"""

open(OUT, "w").write(html)
print(OUT, len(html))

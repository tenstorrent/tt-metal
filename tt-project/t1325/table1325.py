#!/usr/bin/env python3
"""Task 1325: the tables. Reads the row files of measure1325.py and the outputs of the chat's perframe.py and bands.py; writes
TABLE-SAME-EXPORT.txt, TABLE-LUMA-STILL-3SEEDS.txt, TABLE-LUMA-STILL-ONESEED.txt and rows-same-export.json into O.
Renders nothing, measures nothing new. The verdict lines are measure1318.detail_verdict (RULE-SHAPES.txt (iv)), unchanged.

The reading of the still-pixel line (RULE-SHAPES-LUMA-READING.txt, written 04:47 PST 12-05, before any row here):
  a seed is over when two passes are more than 2 levels further from the picture than one pass on still pixels at one of the
  rule's frames (8, 24, the last measured frame), both arms at the same frame; a shape is a still-pixel miss with 2 or more
  of its 3 seeds over. Beside it the narrower count: the same frame over on 2 or more seeds."""
import hashlib
import importlib.util
import json
import os
import re
import statistics
import time
from pathlib import Path

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
_s = importlib.util.spec_from_file_location("measure1318", T / "t1318" / "measure1318.py")
q = importlib.util.module_from_spec(_s)
_s.loader.exec_module(q)  # no side effects on import; nothing of it but CELLS, SEEDS, SHARP and detail_verdict is used
X18 = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds")  # read only
XS = Path("/home/smarton/fasth3/private/two-pass-shapes")  # read only but for the list section, which this script never writes
D1253 = Path("/home/smarton/fasth3/data/t1253/out")  # read only: the one-seed table's stored rows
O = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export")
BOUND = 2.0
ON_LIST = {(1344, 768): (4, 5, 6, 8, 10, 15), (768, 1344): (4, 5, 6, 8), (768, 768): (4, 10, 15)}  # ErosMax, TABLE-SHAPES.txt 02:03 PST 12-05
PAIRS = (("plain", "one", "two"), ("same export", "one_sharp", "two_sharp"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pst(ts=None):
    return time.strftime("%H:%M PST %m-%d", time.gmtime((ts or time.time()) - 8 * 3600))


def write(name, lines):
    tmp = O / (name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, O / name)
    print(f"wrote {O / name} ({len(lines)} lines)")


def label(cell):
    sec, w, h, _ = q.CELLS[cell]
    return f"{sec} s {w}x{h}"


def perframe(p):
    """perframe.py's output -> {mp4 name: {"n", "still", "flicker", "detail": {frame: v}, "luma": {frame: v}}}"""
    out, cur, frames = {}, None, []
    for line in Path(p).read_text().splitlines():
        mm = re.match(r"(\S+\.mp4) frames (\d+) still ([0-9.]+)% flicker ([0-9.]+)", line.strip())
        if mm:
            cur = out.setdefault(Path(mm[1]).name, {"n": int(mm[2]), "still": float(mm[3]), "flicker": float(mm[4])})
            continue
        mm = re.match(r"\s*(frame|detail|luma)\s*:(.*)", line)
        if mm and cur is not None:
            v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", mm[2])]
            if mm[1] == "frame":
                frames = [int(x) for x in v]
            else:
                cur[mm[1]] = dict(zip(frames, v))
    return out


def bands(p):
    """bands.py's output -> {mp4 name: {"finest": {frame: v}, "mid": {...}, "coarse": {...}}}"""
    out, cur = {}, None
    for line in Path(p).read_text().splitlines():
        mm = re.match(r"\s*(finest|mid|coarse)\s+(.*)", line)
        if mm and cur is not None:
            cur[mm[1]] = {int(a): float(b) for a, b in re.findall(r"f(\d+)\s+(-?\d+(?:\.\d+)?)", mm[2])}
        elif line.strip().endswith(".mp4"):
            cur = out.setdefault(Path(line.strip().split()[0]).name, {})
    return out


def mean_of(rows, key):
    """table1318.mean_of: the three seeds' hair, edge and luma averaged at each measured frame."""
    out = {"at": rows[0][key]["at"]}
    for k in ("hair", "edge", "luma"):
        out[k] = [round(statistics.mean(r[key][k][i] for r in rows), 3) for i in range(4)]
    return out


def figs(one, two):
    h = [two["hair"][i] / one["hair"][i] for i in (1, 2, 3)]
    e = [two["edge"][i] / one["edge"][i] for i in (1, 2, 3)]
    d = [abs(two["luma"][i]) - abs(one["luma"][i]) for i in (1, 2, 3)]
    return h, e, d


def figline(one, two):
    h, e, d = figs(one, two)
    return "hair x" + " ".join(f"{x:.2f}" for x in h) + "  edge x" + " ".join(f"{x:.2f}" for x in e) + "  luma " + " ".join(f"{x:+.1f}" for x in d)


def passes(v):
    return not v.startswith("worse")


def sgn(v, f="{:+.1f}"):
    return " ".join("  n/a" if x is None else f.format(x) for x in v)


def still_diff(a, b, tool_a=None, tool_b=None):
    """Levels two passes (b) are further from the picture than one pass (a) on still pixels, at the rule's frames.
    From perframe.py's printed values where it prints the frame, else from the replica (measure1325.stillrow)."""
    out, src = [], []
    for i, f in enumerate(a["at"]):
        if tool_a and tool_b and f in tool_a.get("luma", {}) and f in tool_b.get("luma", {}):
            out.append(abs(tool_b["luma"][f]) - abs(tool_a["luma"][f]))
            src.append("tool")
        else:
            out.append(abs(b["luma_still"][i]) - abs(a["luma_still"][i]))
            src.append("replica")
    return out, src


def main():
    R = {(c, s): json.loads((O / "rows" / f"{c}-s{s}-2psharp.json").read_text()) for c in q.CELLS for s in q.SEEDS}
    S = json.loads((O / "rows" / "still-rows.json").read_text())
    CK = json.loads((O / "rows" / "check-export.json").read_text())
    PF_OLD = perframe(X18 / "perframe.txt")  # task 1318's run, the tool before 05:09 PST 12-05 (b0b87a0e...): compared only, never beside a new figure
    PFS = perframe(O / "perframe-sharp.txt")  # the tool as it stands since 05:09 PST (918e87ff...): both sharpened arms
    PF = {**perframe(O / "perframe-plain.txt"), **PFS}  # all four arms from the one version of the tool
    PF1 = perframe(O / "perframe-oneseed.txt")
    for dst, f106 in ((PF, "perframe-4s-f106.txt"), (PF1, "perframe-oneseed-4s-f106.txt")):  # frame 106 of the 4 s clips: the same tool with that frame printed (pf106.py)
        for n_, d_ in perframe(O / f106).items():
            for k_ in ("detail", "luma"):
                dst[n_][k_][106] = d_[k_][106]
    B = bands(O / "bands.txt") if (O / "bands.txt").exists() else {}
    tools = {
        "perframe.py": sha("/home/smarton/chat-run/perframe.py"), "bands.py": sha("/home/smarton/chat-run/bands.py"),
        "measure1253.py": sha(T / "t1253" / "measure1253.py"), "measure1318.py": sha(T / "t1318" / "measure1318.py"),
        "measure1325.py": sha(T / "t1325" / "measure1325.py"), "table1325.py": sha(T / "t1325" / "table1325.py"),
    }  # fmt: skip
    head_sha = {n: (O / n).read_text().split()[0] if (O / n).exists() else "not written yet" for n in ("perframe-sharp.txt", "bands.txt", "perframe-oneseed.txt")}
    J = {"written": pst(), "tools": tools, "rows": {}, "cells": {}, "one_seed": {}}

    # ---------------------------------------------------------------- TABLE-SAME-EXPORT.txt
    L = []
    L += [
        f"Task 1325: the 8 portrait and square two-pass shapes of task 1318, read again with the same export on both arms. Written {pst()}.",
        "",
        "What was done: the 24 two-pass clips (8 shapes x seeds 42, 44, 43) were exported again on CPU from task 1318's kept",
        "lossless frames with the export it used for its sharpened one-pass arm, and measured with the rule's own tool beside the",
        "sharpened one-pass rows. Nothing was rendered. ErosMax (file v1t), hedgehog ex4 start picture, the same noise in both arms",
        "of a seed. One pass = 6 Euler forwards as served; two passes = 8 LCM forwards at 2/3 size, the learned upscaler, 3 LCM.",
        "",
        "export: x264 veryfast crf 17, mbtree=0, from lossless frames, raw; beside it the same with -vf unsharp=5:5:0.5:5:5:0, here on both arms.",
        "verdict: RULE-SHAPES.txt (iv) on detail and luma, the lines of task 1318 (measure1318.detail_verdict), unchanged. PSNR/PCC",
        "  were task 1318's first pass only; VBench is not run here; a first-pass miss is reported, never a drop.",
        "detail: hair scale and edge scale at native size against the conditioning picture, frames 0, 8, 24, 120 (the last frame,",
        "  106, on 4 s clips), with crops (crops/<shape>-hair-same-export.png here; task 1318's crops/ for the plain arms).",
        "  Worse when two passes are more than 10% under one pass at frame 8, 24 or the last measured frame at either scale;",
        "  luma worse when two passes are more than 2 grey levels further from the picture than one pass at one of those frames.",
        "  A row passes when its verdict does not start with 'worse'. A shape holds when its three-seed mean passes.",
        "reconcile: no new timing here; seconds per clip are quoted from task 1318's table only.",
        f"check of the export route: task 1318's sharpened one-pass clip made again here: same bytes {CK.get('same_bytes')}, same row {CK.get('same_row')}.",
        "No person has watched any of these clips play. The new sharpened two-pass clips and pair videos are unwatched.",
        "",
        "=== 1. PER SHAPE AND SEED (two passes over one pass at frames 8, 24, last; luma: grey levels further (+) or closer (-)) ===",
    ]
    npass = {"same export": 0, "plain": 0}
    changed, stored_diff = [], []
    for cell in q.CELLS:
        for seed in q.SEEDS:
            r = R[(cell, seed)]
            vs, vp = q.detail_verdict(r["one_sharp"], r["two_sharp"]), q.detail_verdict(r["one"], r["two"])
            assert vs == r["verdict_same_export"] and vp == r["verdict_plain"], (cell, seed)
            if vp != r.get("verdict_plain_task1318"):
                stored_diff.append(f"{cell} s{seed}: here '{vp}', task 1318 stored '{r.get('verdict_plain_task1318')}'")
            npass["same export"] += passes(vs)
            npass["plain"] += passes(vp)
            if passes(vs) != passes(vp):
                changed.append(f"{label(cell)} seed {seed}: plain {'PASS' if passes(vp) else 'MISS'} ({vp}) -> same export {'PASS' if passes(vs) else 'MISS'} ({vs})")
            at = r["two_sharp"]["at"]
            L.append(f"{label(cell):<14} seed {seed}  (frames {at[1]} {at[2]} {at[3]})")
            L.append(f"    both arms sharpened  {'PASS' if passes(vs) else 'MISS'}  {vs:<34} {figline(r['one_sharp'], r['two_sharp'])}")
            L.append(f"    both arms plain      {'PASS' if passes(vp) else 'MISS'}  {vp:<34} {figline(r['one'], r['two'])}")
            L.append(f"    pair video (both sharpened): clips/{r['clips']['pair_sharp']}")
            J["rows"][f"{cell}-s{seed}"] = {
                "same_export": {"verdict": vs, "pass": passes(vs), "figs": [[round(x, 3) for x in v] for v in figs(r["one_sharp"], r["two_sharp"])]},
                "plain": {"verdict": vp, "pass": passes(vp), "figs": [[round(x, 3) for x in v] for v in figs(r["one"], r["two"])]},
            }  # fmt: skip
    L += [
        "",
        f"ROWS PASSING: both arms sharpened {npass['same export']} of 24; both arms plain {npass['plain']} of 24 (task 1318's table: 19 of 24).",
        "rows whose pass or miss changes with the export: " + ("none" if not changed else ""),
    ]
    L += [f"  {c}" for c in changed]
    L += ["plain verdicts recomputed here against task 1318's stored ones: " + ("all 24 the same" if not stored_diff else "; ".join(stored_diff))]

    L += ["", "=== 2. THREE-SEED MEANS (the shape's verdict; the same averaging as task 1318's table) ==="]
    for cell in q.CELLS:
        rows = [R[(cell, s)] for s in q.SEEDS]
        ms1, ms2 = mean_of(rows, "one_sharp"), mean_of(rows, "two_sharp")
        mp1, mp2 = mean_of(rows, "one"), mean_of(rows, "two")
        vs, vp = q.detail_verdict(ms1, ms2), q.detail_verdict(mp1, mp2)
        ps = sum(J["rows"][f"{cell}-s{s}"]["same_export"]["pass"] for s in q.SEEDS)
        pp = sum(J["rows"][f"{cell}-s{s}"]["plain"]["pass"] for s in q.SEEDS)
        L.append(f"{label(cell):<14} both sharpened: {'HOLDS' if passes(vs) else 'DOES NOT HOLD'} ({vs}; seeds passing {ps}/3)  {figline(ms1, ms2)}")
        L.append(f"{'':<14} both plain:     {'HOLDS' if passes(vp) else 'DOES NOT HOLD'} ({vp}; seeds passing {pp}/3)  {figline(mp1, mp2)}")
        J["cells"][cell] = {
            "label": label(cell), "frames": q.CELLS[cell][3],
            "same_export": {"verdict": vs, "holds": passes(vs), "seeds_pass": ps, "figs": [[round(x, 3) for x in v] for v in figs(ms1, ms2)]},
            "plain": {"verdict": vp, "holds": passes(vp), "seeds_pass": pp, "figs": [[round(x, 3) for x in v] for v in figs(mp1, mp2)]},
        }  # fmt: skip

    # flicker: the rule's own row, with and without the filter
    L += [
        "",
        "=== 3. FLICKER, BOTH ARMS, WITH AND WITHOUT THE FILTER (the sharpen's cost beside its gain) ===",
        "The rule's flicker row (mean absolute frame-to-frame change in the text window and the leaves window, grey levels) is",
        "not in the verdict at these sizes: neither window is a still region there (task 1318's looks.json, every cell and seed).",
        "It is given because the spec asks for it. 'still' is perframe.py's flicker on its still pixels; 'shake' is the block",
        "shake of task 1318 (quarter-pixel units, median of the still quarter of blocks), a supporting figure without a bound; here the mean of the values its motion row gives (text and leaves windows).",
        "",
        "shape          seed | text: one | one sharp | two | two sharp | leaves: one | one sharp | two | two sharp | still: one | one sharp | two | two sharp | shake: one | one sharp | two | two sharp",
    ]
    F = {k: [] for k in ("text", "leaves", "still", "shake", "hair", "edge")}
    over115 = {"plain": 0, "same export": 0}
    for cell in q.CELLS:
        for seed in q.SEEDS:
            r = R[(cell, seed)]
            c = r["clips"]
            arms = (r["one"], r["one_sharp"], r["two"], r["two_sharp"])
            mo = (r["one_motion"], r["one_sharp_motion"], r["two_motion"], r["two_sharp_motion"])
            pfa = (PF.get(Path(c["one"]).name), PF.get(Path(c["one_sharp"]).name), PF.get(Path(c["two"]).name), PFS.get(Path(c["two_sharp"]).name))
            tx, lv = [a["flicker_text"] for a in arms], [a["flicker_leaves"] for a in arms]
            st = [p["flicker"] if p else None for p in pfa]
            sh = [statistics.mean(m_["shake_q25_med"]) if m_ and m_.get("shake_q25_med") else None for m_ in mo]
            F["text"].append(tx), F["leaves"].append(lv), F["still"].append(st), F["shake"].append(sh)
            F["hair"].append([[a["hair"][i] for i in (1, 2, 3)] for a in arms])
            F["edge"].append([[a["edge"][i] for i in (1, 2, 3)] for a in arms])
            over115["plain"] += tx[2] > 1.15 * tx[0] or lv[2] > 1.15 * lv[0]
            over115["same export"] += tx[3] > 1.15 * tx[1] or lv[3] > 1.15 * lv[1]
            f2 = lambda v: " | ".join("  n/a" if x is None else f"{x:5.2f}" for x in v)  # noqa: E731
            L.append(f"{label(cell):<14} s{seed}  | {f2(tx)} | {f2(lv)} | {f2(st)} | {f2(sh)}")
            J["rows"][f"{cell}-s{seed}"]["flicker"] = {"order": ["one", "one_sharp", "two", "two_sharp"], "text": tx, "leaves": lv, "still": st, "shake": sh}
    mean4 = lambda rows, i: statistics.mean(r[i] for r in rows if r[i] is not None)  # noqa: E731
    L += ["", "means over the 24 rows (one | one sharp | two | two sharp), and what the filter does to each arm:"]
    cost = {}
    for k, name in (("text", "text window flicker"), ("leaves", "leaves window flicker"), ("still", "still-pixel flicker (perframe.py)"), ("shake", "block shake")):
        v = [mean4(F[k], i) for i in range(4)]
        cost[k] = {"means": [round(x, 3) for x in v], "one_sharp_over_plain": round(v[1] / v[0], 3), "two_sharp_over_plain": round(v[3] / v[2], 3), "two_over_one_plain": round(v[2] / v[0], 3), "two_over_one_sharp": round(v[3] / v[1], 3)}  # fmt: skip
        L.append(f"  {name:<34} {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f}   filter: one pass x{v[1] / v[0]:.2f}, two passes x{v[3] / v[2]:.2f}   two over one: plain x{v[2] / v[0]:.2f}, both sharpened x{v[3] / v[1]:.2f}")
    for k, name in (("hair", "hair-scale detail (frames 8, 24, last)"), ("edge", "edge-scale detail (frames 8, 24, last)")):
        v = [statistics.mean(x for r in F[k] for x in r[i]) for i in range(4)]
        cost[k] = {"means": [round(x, 3) for x in v], "one_sharp_over_plain": round(v[1] / v[0], 3), "two_sharp_over_plain": round(v[3] / v[2], 3), "two_over_one_plain": round(v[2] / v[0], 3), "two_over_one_sharp": round(v[3] / v[1], 3)}  # fmt: skip
        L.append(f"  {name:<34} {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f}   filter: one pass x{v[1] / v[0]:.2f}, two passes x{v[3] / v[2]:.2f}   two over one: plain x{v[2] / v[0]:.2f}, both sharpened x{v[3] / v[1]:.2f}")
    L += [
        f"  rows where two passes flicker more than 1.15 x one pass in the text or the leaves window (the rule's line, not judged here): plain {over115['plain']} of 24, both sharpened {over115['same export']} of 24.",
        "  The detail measure is a share of the start picture's, and the picture is not sharpened: the filter raises the measure",
        "  by itself. It is the gain as the rule's tool reads it, not a statement that the clip looks that much sharper.",
    ]
    J["filter_cost_gain"] = cost
    J["flicker_rows_over_1.15"] = over115

    # bands.py
    L += [
        "",
        "=== 4. bands.py (the chat's tool): detail by band as a share of the start picture's, two passes over one pass ===",
        "three-seed mean of the ratio at frames 8, 24, 120 (8, 24 on 4 s clips); plain | both sharpened",
    ]
    for cell in q.CELLS:
        parts = []
        for band in ("finest", "mid", "coarse"):
            seg = []
            for _, a, b in PAIRS:
                rs = []
                for seed in q.SEEDS:
                    c = R[(cell, seed)]["clips"]
                    ba, bb = B.get(c[a]), B.get(c[b])
                    if ba and bb and band in ba and band in bb:
                        rs.append([bb[band][f] / ba[band][f] for f in (8, 24, 120) if f in ba[band] and f in bb[band] and ba[band][f]])
                seg.append(" ".join(f"{statistics.mean(x[i] for x in rs):.2f}" for i in range(min(map(len, rs)))) if len(rs) == 3 else "n/a")
            parts.append(f"{band} x{seg[0]} | x{seg[1]}")
        L.append(f"{label(cell):<14} " + "   ".join(parts))
    L.append(f"clips in bands.txt: {len(B)} of 72 (4 arms x the 18 rows of 121 frames or more). bands.py as it stands since 05:09 PST 12-05 raises TypeError on a clip under 121 frames (bands.err), so the 4 s shapes have no bands row.")

    # perframe.py detail cross-check on the same-export pair
    pts, worst, sides = 0, 0.0, []
    for cell in q.CELLS:
        for seed in q.SEEDS:
            r = R[(cell, seed)]
            a, b = PFS.get(Path(r["clips"]["one_sharp"]).name), PFS.get(Path(r["clips"]["two_sharp"]).name)
            if not a or not b:
                continue
            for i in (1, 2, 3):
                f = r["two_sharp"]["at"][i]
                if f in a["detail"] and f in b["detail"]:
                    t, row = b["detail"][f] / a["detail"][f], r["two_sharp"]["hair"][i] / r["one_sharp"]["hair"][i]
                    pts += 1
                    worst = max(worst, abs(t - row))
                    if (t < 0.9) != (row < 0.9):
                        sides.append(f"{cell} s{seed} frame {f}: perframe x{t:.3f}, row x{row:.3f}")
    # the one-pass sharpened clips were run by both tasks: the same tool must print the same values
    same = [n for n in PFS if n in PF_OLD]
    mv = {k: max(abs(PFS[n][k][f] - PF_OLD[n][k][f]) for n in same for f in (8, 24, 120) if f in PFS[n][k] and f in PF_OLD[n][k]) for k in ("detail", "luma")}
    drift = [n for n in same if any(PFS[n][k][f] != PF_OLD[n][k][f] for k in ("detail", "luma") for f in (8, 24) )]
    L += [
        "",
        "=== 5. CROSS-CHECK with perframe.py (the chat's tool as it stands since 05:09:34 PST 12-05, with its 16-pixel margin) ===",
        "every perframe.py figure in this file is from that one version (sha256 below), on all four arms; none from task 1318's run of the earlier version sits beside them.",
        f"detail, two passes sharpened over one pass sharpened, perframe.py against the rows' hair scale: {pts} shared points, largest difference of the two ratios {worst:.3f};",
        f"  points on different sides of the x0.90 bound: {len(sides)}" + (" (" + "; ".join(sides) + ")" if sides else ""),
        f"the {len(same)} one-pass sharpened clips were read before the tool's change (task 1318's run, sha256 b0b87a0e...) and after it (this run): {len(drift)} of them print a different detail or luma at frame 8 or 24;",
        f"  the largest change at frames 8, 24, 120: detail {mv['detail']:.2f} (share of the picture's), luma {mv['luma']:.1f} levels. That is why the plain arms were read again with the tool as it stands (perframe-plain.txt).",
        "",
        "=== TOOLS AND FILES ===",
    ]
    L += [f"  {k} sha256 {v}" for k, v in tools.items()]
    L += [f"  first line of {n}: tool sha256 {v}" for n, v in head_sha.items()]
    L += [
        "  rows: rows/<shape>-s<seed>-2psharp.json (24), rows/check-export.json, rows/still-rows.json, rows-same-export.json",
        "  clips: clips/ (24 two-pass clips sharpened, 24 pair videos of both sharpened arms); the one-pass sharpened and the plain",
        "    clips are task 1318's, in ../three-seeds/clips/ (not copied, not rewritten)",
        "  the luma line on still pixels: TABLE-LUMA-STILL-3SEEDS.txt and TABLE-LUMA-STILL-ONESEED.txt beside this file",
        "  the card's read on a sharpen after the decode: CARD-SHARPEN.txt beside this file",
        "  task 1318's table (both arms plain; never rewritten): ../three-seeds/TABLE-3SEEDS.txt",
    ]
    write("TABLE-SAME-EXPORT.txt", L)

    # ---------------------------------------------------------------- TABLE-LUMA-STILL-3SEEDS.txt
    L = [
        f"Task 1325: the luma line on still pixels beside the whole frame, the 24 rows of task 1318's TABLE-3SEEDS.txt. Written {pst()}.",
        "",
        "The reading (RULE-SHAPES-LUMA-READING.txt, written 04:47 PST 12-05, before any row here): the +2 luma line keeps its",
        "verdict on the whole-frame mean, the tool of the rule's own table, so verdicts already told do not move. The still-pixel",
        "luma (perframe.py as fixed 02:50 PST 12-05) is given beside every row. A shape whose two-pass arm is more than 2 grey",
        "levels further from the picture than one pass on still pixels, at the same frame, on 2 or more of its 3 seeds is marked",
        "still-pixel miss.",
        "The tool changed once more at 05:09:34 PST 12-05 (a 16-pixel border left out of every figure): every still-pixel figure here",
        "is from that version, on all four arms; frame 106 of the 4 s clips is the same tool with that frame printed (tt-project/t1325/pf106.py).",
        "How it is applied here (fixed before the rows were computed): a seed is OVER when two passes are more than 2 further than",
        "one pass at frame 8, 24 or the last measured frame, both arms at the same frame; a shape is a STILL-PIXEL MISS with 2 or",
        "more seeds over. The narrower count (the same frame over on 2 or more seeds) is given beside it. The mark is taken on the",
        "plain exports, the pair the rule's verdict stands on; the same-export pair is given beside, and a shape is treated as a",
        "miss if either pair makes it one.",
        "",
        "Columns: grey levels two passes are further from the start picture than one pass (+) or closer (-), at frames 8, 24, last.",
        "  whole frame: the rule's tool (measure1253: frame mean minus the picture's mean, full-range grey levels 0-255).",
        "  still pixels: perframe.py's set (|5x5 mean of frame 24 - of frame 8| < 3), its own set in each clip; the values are",
        "    perframe.py's printed ones, in the levels the clip stores (16-235; 1 stored level = 1.16 full-range grey levels).",
        "    perframe.py prints no frame past 48 on a clip under 121 frames: the 4 s clips' last frame (106) comes from the same tool",
        "    with that frame in its list (tt-project/t1325/pf106.py) and is counted. The still set is chosen on frames 8 and 24, so a pixel in it",
        "    need not be still at the last frame: 'frames 8, 24 only' gives the seeds over without the last frame.",
        "  still %: share of the frame that is still, one pass / two passes.",
        "",
        "shape          seed | whole frame, plain      | whole frame, same export | still pixels, plain          | still pixels, same export    | still % plain | same export",
    ]
    rep_gap, rep_pts, unit_flags, row_marks = 0.0, 0, [], {}
    for cell in q.CELLS:
        for seed in q.SEEDS:
            r, s = R[(cell, seed)], S["three_seeds"][f"{cell}-s{seed}"]
            c = r["clips"]
            tool = {"one": PF.get(Path(c["one"]).name), "two": PF.get(Path(c["two"]).name), "one_sharp": PFS.get(Path(c["one_sharp"]).name) or PF.get(Path(c["one_sharp"]).name), "two_sharp": PFS.get(Path(c["two_sharp"]).name)}
            # the replica against the tool's printed values
            for k, t in tool.items():
                if not t:
                    continue
                for i, f in enumerate(s[k]["at"]):
                    if f in t["luma"]:
                        rep_pts += 1
                        rep_gap = max(rep_gap, abs(t["luma"][f] - s[k]["luma_still"][i]))
            cols, mark = [], {}
            for name, a, b in PAIRS:
                h, e, d = figs(r[a], r[b])
                cols.append(f"{sgn(d):<17} {'OVER' if max(d) > BOUND else 'ok':<5}")
                mark[f"whole {name}"] = [x > BOUND for x in d]
            for name, a, b in PAIRS:
                d, src = still_diff(s[a], s[b], tool[a], tool[b])
                rep = [abs(s[b]["luma_still"][i]) - abs(s[a]["luma_still"][i]) for i in range(3)]
                txt = " ".join(f"{x:+.1f}" + ("*" if sr == "replica" else "") for x, sr in zip(d, src))
                cols.append(f"{txt:<21} {'OVER' if max(d) > BOUND else 'ok':<5}")
                mark[f"still {name}"] = [x > BOUND for x in d]
                mark[f"still {name} tool only"] = [x > BOUND for x in d[:2]]
                mark[f"still {name} values"] = [round(x, 2) for x in d]
                mark[f"still {name} replica"] = [round(x, 2) for x in rep]
                for x, f, rp in zip(d, s[a]["at"], rep):
                    if not s[a]["full_range"] and BOUND * 219 / 255 < x <= BOUND:
                        unit_flags.append(f"{cell} s{seed} {name} frame {f}: {x:+.2f} stored levels = {x * 255 / 219:+.2f} full-range")
                    if abs(x - BOUND) <= 0.1001:
                        unit_flags.append(f"{cell} s{seed} {name} frame {f}: {x:+.2f} from two values printed to one decimal (each rounds by up to 0.05, so the bound is within the rounding)")
            pct = lambda a, b: f"{s[a]['still_pct']:.0f}% / {s[b]['still_pct']:.0f}%"  # noqa: E731
            L.append(f"{label(cell):<14} s{seed}  | {cols[0]} | {cols[1]}  | {cols[2]} | {cols[3]} | {pct('one', 'two'):<13} | {pct('one_sharp', 'two_sharp')}")
            row_marks[(cell, seed)] = mark
            J["rows"][f"{cell}-s{seed}"]["luma"] = {k: v for k, v in mark.items()}
            J["rows"][f"{cell}-s{seed}"]["luma"]["at"] = s["one"]["at"]
            J["rows"][f"{cell}-s{seed}"]["luma"]["whole_tool_units"] = {
                name: [round(abs(s[b]["luma_whole_tool"][i]) - abs(s[a]["luma_whole_tool"][i]), 2) for i in range(3)] for name, a, b in PAIRS
            }
    L += ["", "=== PER SHAPE: seeds over the +2 line (of 3), and the mark ==="]
    L.append("shape          | whole frame: plain | same export | still pixels: plain | same export | same frame on 2+ seeds: plain | same export | frames 8, 24 only: plain | same export | mark")
    for cell in q.CELLS:
        cnt, sameframe, tool_only = {}, {}, {}
        for kind in ("whole", "still"):
            for name, _, _ in PAIRS:
                ms = [row_marks[(cell, s)][f"{kind} {name}"] for s in q.SEEDS]
                cnt[(kind, name)] = sum(any(m_) for m_ in ms)
                sameframe[(kind, name)] = max(sum(m_[i] for m_ in ms) for i in range(3)) >= 2
        for name, _, _ in PAIRS:
            tool_only[name] = sum(any(row_marks[(cell, s)][f"still {name} tool only"]) for s in q.SEEDS)
        miss_plain, miss_same = cnt[("still", "plain")] >= 2, cnt[("still", "same export")] >= 2
        mark = "STILL-PIXEL MISS" if miss_plain or miss_same else "not a miss"
        if miss_plain != miss_same:
            mark += f" (on the {'plain' if miss_plain else 'same-export'} pair only)"
        yn = lambda b: "yes" if b else "no"  # noqa: E731
        L.append(
            f"{label(cell):<14} | {cnt[('whole', 'plain')]}/3                | {cnt[('whole', 'same export')]}/3         | {cnt[('still', 'plain')]}/3                 | {cnt[('still', 'same export')]}/3         "
            f"| {yn(sameframe[('still', 'plain')]):<28} | {yn(sameframe[('still', 'same export')]):<11} | {tool_only['plain']}/3              | {tool_only['same export']}/3         | {mark}"
        )
        J["cells"][cell]["luma"] = {
            "whole_seeds_over": {n: cnt[("whole", n)] for n, _, _ in PAIRS}, "still_seeds_over": {n: cnt[("still", n)] for n, _, _ in PAIRS},
            "still_same_frame_2_seeds": {n: sameframe[("still", n)] for n, _, _ in PAIRS}, "still_seeds_over_frames_8_24_only": tool_only,
            "still_pixel_miss": miss_plain or miss_same, "still_pixel_miss_plain": miss_plain, "still_pixel_miss_same_export": miss_same,
        }  # fmt: skip
    L += [
        "",
        "values the units could move: a still-pixel difference between 1.72 and 2.00 stored levels is over 2 full-range grey levels;",
        "and a difference within 0.1 of the bound, since the tool prints one decimal:",
    ]
    L += [f"  {u}" for u in unit_flags] or ["  none"]
    L += [
        f"the replica in rows/still-rows.json (measure1325.stillrow, written against the tool before its 05:09 PST change, no margin) against the tool's printed luma as it stands: {rep_pts} shared points, largest difference {rep_gap:.3f} levels; the replica is used for no mark and no figure here.",
        "whole frame in perframe.py's own units (stored levels, cover-cropped picture) is in rows-same-export.json beside each row.",
        "",
        f"tools: perframe.py sha256 {tools['perframe.py']}; measure1253.py sha256 {tools['measure1253.py']}; measure1325.py sha256 {tools['measure1325.py']}",
        "sources: perframe-plain.txt (the plain arms), perframe-sharp.txt (both sharpened arms), perframe-4s-f106.txt (frame 106 of the 4 s clips),",
        "  rows/still-rows.json (whole frame), rows/<shape>-s<seed>-2psharp.json.",
        "No person has watched any of these clips play.",
    ]
    write("TABLE-LUMA-STILL-3SEEDS.txt", L)

    # ---------------------------------------------------------------- TABLE-LUMA-STILL-ONESEED.txt
    stored = {}
    for p in sorted(D1253.glob("stage*-rows.json")):
        for pr in json.loads(p.read_text())["pairs"]:
            stored[pr["tag"]] = (p.name, pr)
    L = [
        f"Task 1325: the luma line on still pixels beside the whole frame, the ErosMax rows of the one-seed table TABLE-SHAPES.txt (seed 44). Written {pst()}.",
        "",
        "Clips: ../clips/erosmax-<sec>s-<WxH>-one-pass-f6-s44.mp4 and ...-two-pass-f8-s44.mp4, the one-seed table's own exports",
        "(x264 veryfast crf 17, yuv420p, no sharpen, on both arms). Nothing was rendered or exported for this table.",
        "Columns as in TABLE-LUMA-STILL-3SEEDS.txt: grey levels two passes are further from the picture than one pass (+) or closer",
        "(-) at frames 8, 24, last. whole frame = the one-seed table's stored rows (measure1253); still pixels = perframe.py's",
        "printed values (stored levels); frame 106 of the 4 s clips is the same tool with that frame in its list (pf106.py).",
        "One seed only: no still-pixel-miss mark can be given from this table (the reading needs 2 of 3 seeds).",
        "",
        "shape            | on the two-pass list | whole frame          | still pixels            | still % one / two | the one-seed table's verdict (stored row)",
    ]
    n_on, n_miss, missing, rule_gap = 0, [], [], 0.0
    for tag, s in S["one_seed"].items():
        if "missing" in s:
            missing.append(f"{tag}: {', '.join(Path(x).name for x in s['missing'])}")
            continue
        sec, (w, h) = s["sec"], s["size"]
        on = sec in ON_LIST[(w, h)]
        st = stored.get(tag)
        if st:
            d = figs(st[1]["one"], st[1]["two"])[2]
            # the replica's whole frame (rule's units) against the stored row, where the frames are the same
            for i, f in enumerate(s["one"]["at"]):
                if s["one"]["luma_whole_rule"] and st[1]["one"]["at"][i + 1] == f:
                    rule_gap = max(rule_gap, abs(s["one"]["luma_whole_rule"][i] - st[1]["one"]["luma"][i + 1]), abs(s["two"]["luma_whole_rule"][i] - st[1]["two"]["luma"][i + 1]))
        else:
            d = [abs(s["two"]["luma_whole_rule"][i]) - abs(s["one"]["luma_whole_rule"][i]) for i in range(3)]
        a, b = PF1.get(Path(s["one"]["clip"]).name), PF1.get(Path(s["two"]["clip"]).name)
        ds, src = still_diff(s["one"], s["two"], a, b)
        txt = " ".join(f"{x:+.1f}" + ("*" if sr == "replica" else "") for x, sr in zip(ds, src))
        n_on += on
        if max(ds) > BOUND:
            n_miss.append(f"{sec} s {w}x{h}" + (" (on the list)" if on else " (off the list)"))
        L.append(
            f"{sec:>2} s {w}x{h:<9} | {'yes' if on else 'no':<20} | {sgn(d):<16} {'OVER' if max(d) > BOUND else 'ok':<4}| {txt:<19} {'OVER' if max(ds) > BOUND else 'ok':<4}| "
            f"{s['one']['still_pct']:.0f}% / {s['two']['still_pct']:.0f}%{'':<8} | {st[1]['verdict'] if st else 'no stored row found'}" + ("" if st else " (whole frame from the same lines run here)")
        )
        J["one_seed"][tag] = {"on_list": on, "whole": [round(x, 2) for x in d], "still": [round(x, 2) for x in ds], "still_src": src, "still_pct": [s["one"]["still_pct"], s["two"]["still_pct"]], "stored_verdict": st[1]["verdict"] if st else None}  # fmt: skip
    L += [
        "",
        f"rows: {len(J['one_seed'])} ErosMax pairs read ({n_on} of them on the two-pass list). Over the +2 line on still pixels: " + (", ".join(n_miss) if n_miss else "none") + ".",
        "rows of TABLE-SHAPES.txt whose clips are not on disk: " + ("; ".join(missing) if missing else "none of the ErosMax pairs"),
        "rows of TABLE-SHAPES.txt left out: the Mystic rows (no Mystic work in this task) and the fallback singles (one arm only, nothing to compare).",
        f"the same lines run here against the stored rows, whole frame in the rule's units: largest difference {rule_gap:.2f} grey levels.",
        "The flicker lines of the one-seed table's stored verdicts ('swims') are the rule's as that table read them; they are not re-read here.",
        f"tools: perframe.py sha256 {tools['perframe.py']} (perframe-oneseed.txt); measure1253.py sha256 {tools['measure1253.py']}",
        "No person has watched any of these clips play.",
    ]
    write("TABLE-LUMA-STILL-ONESEED.txt", L)
    J["npass"] = npass
    J["changed"] = changed
    J["unit_flags"] = unit_flags
    tmp = O / "rows-same-export.json.tmp"
    tmp.write_text(json.dumps(J, indent=1) + "\n")
    os.replace(tmp, O / "rows-same-export.json")
    # the decision inputs, short
    for cell in q.CELLS:
        c = J["cells"][cell]
        print(f"{label(cell):<14} same export {'HOLDS' if c['same_export']['holds'] else 'NO'} ({c['same_export']['seeds_pass']}/3) | plain {'HOLDS' if c['plain']['holds'] else 'NO'} ({c['plain']['seeds_pass']}/3) | still over plain {c['luma']['still_seeds_over']['plain']}/3, same export {c['luma']['still_seeds_over']['same export']}/3 | miss {c['luma']['still_pixel_miss']}")
    print("rows passing:", npass)


if __name__ == "__main__":
    main()

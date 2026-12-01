#!/usr/bin/env python3
"""Task 1068: the pitch table, the matching and the verdict by RULE.txt, and the sheet of the matched windows.

  match1068.py table    prints the tables and the verdict (TABLE.txt) and writes verdict.json
  match1068.py sheet    writes matched.png (gray crops at frame 40 and a time slice of each window)
Reads rows.jsonl (pitch1068.py scan), bn.jsonl (bn1068.py) and widths.json in the deliverable folder.
"""
import itertools
import json
import os
import sys
from statistics import median as med

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import OUT, clips  # noqa: E402

EXPORT = ("export: ours = x264 veryfast crf 17, no sharpen, from lossless frames (blx04 job 703); Chili's = its own\n"
          "        files as downloaded (x264 crf 17 by task 1064's reading of the files). One crf, not one encoder run:\n"
          "        there are no lossless frames of Chili's clips. Task 1064 put our frames through Chili's encoder\n"
          "        settings and the fur kept its numbers (3.35 / 5.72 against 3.29 / 5.82 lossless).")
ATT = "attention: ours = dense on every forward (every 'ours' row); Chili's = not known (every 'chili' row)."


def load():
    rows = [json.loads(l) for l in open(f"{OUT}/rows.jsonl")]
    bn = {(b["clip"], b["x"], b["y"]): b for b in (json.loads(l) for l in open(f"{OUT}/bn.jsonl"))}
    dmax = 0.0
    for r in rows:
        b = bn[(r["clip"], r["x"], r["y"])]
        dmax = max(dmax, abs(b["F"] - r["F"]), abs(b["A"] - r["A"]))
        r["F"], r["A"] = b["F"], b["A"]  # the table's numbers come from bandnoise.py itself
        r["ours"] = r["clip"].startswith("ours")
    return rows, dmax


def equal(p, q):
    return p is not None and q is not None and max(p, q) / min(p, q) <= 1.10


def analyse(rows, est, pick=lambda r: not r["ours"] and r["mode"] == "t2v", same=None):
    ours = [r for r in rows if r["ours"]]
    chili = [r for r in rows if pick(r)]
    o = {"est": est, "ours_windows": len(ours), "chili_windows": len(chili),
         "ours_pitch": sorted(r[est] for r in ours if r[est]), "chili_pitch": sorted(r[est] for r in chili if r[est])}
    for k in "FA":
        o["G_" + k] = med([r[k] for r in ours]) / med([r[k] for r in chili])
    m, used = [], set()
    for r in ours:
        ps = [c for c in chili if equal(r[est], c[est]) and (same is None or same(r, c))]
        if not ps:
            continue
        used |= {(c["clip"], c["x"], c["y"]) for c in ps}
        e = {"clip": r["clip"], "x": r["x"], "y": r["y"], "pitch": r[est], "F": r["F"], "A": r["A"], "n": len(ps),
             "clips": len({c["clip"] for c in ps})}
        for k in "FA":
            e["c" + k] = med([c[k] for c in ps])
            e["r" + k] = r[k] / e["c" + k]
        m.append(e)
    o["matched"], o["used"] = m, sorted(used)
    o["n_ours"], o["n_chili"], o["n_chili_clips"] = len(m), len(used), len({u[0] for u in used})
    for k in "FA":
        o["R_" + k] = med([e["r" + k] for e in m]) if m else None
    # spread: larger / smaller between windows of equal pitch on one side
    pc = [(a, b) for a, b in itertools.combinations(chili, 2) if a["clip"] != b["clip"] and equal(a[est], b[est])]
    po = [(a, b) for a, b in itertools.combinations(ours, 2) if a["clip"][-3:] != b["clip"][-3:] and equal(a[est], b[est])]
    for name, pairs in (("chili", pc), ("ours", po)):
        for k in "FA":
            s = [max(a[k], b[k]) / min(a[k], b[k]) for a, b in pairs]
            o[f"spread_{name}_{k}"] = med(s) if s else None
        o[f"spread_{name}_pairs"] = len(pairs)
    return o


def verdict(o):
    if not o["matched"]:
        return "stop: no window of ours has a Chili window of equal pitch here"
    rf, ra = o["R_F"], o["R_A"]
    if rf <= 1.15 and ra <= 1.15:
        v = "the gap is the framing"
    elif rf >= 1.30 or ra >= 1.30:
        v = "the gap stays at equal size"
    else:
        v = "both (share that stays: F %s, A %s)" % tuple(
            "%.0f%%" % (100 * (o["R_" + k] - 1) / (o["G_" + k] - 1)) if o["G_" + k] > 1 else "n/a" for k in "FA")
    if o["n_ours"] < 3 or o["n_chili"] < 3 or o["n_chili_clips"] < 2:
        v = "an indication, not a verdict: " + v
    return v


def line(o, name, what="at equal pitch", rule=True):
    if not o["matched"]:
        return f"{name}: no matching windows (ours {o['ours_pitch'][:1]}-{o['ours_pitch'][-1:]}, theirs {o['chili_pitch'][:1]}-{o['chili_pitch'][-1:]})"
    return (f"{name}: G_F {o['G_F']:.2f}  G_A {o['G_A']:.2f} | {what} R_F {o['R_F']:.2f}  R_A {o['R_A']:.2f} | "
            f"{o['n_ours']} of {o['ours_windows']} windows of ours matched to {o['n_chili']} of {o['chili_windows']} "
            f"in {o['n_chili_clips']} clips" + (f" -> {verdict(o)}" if rule else ""))


def fp(v):
    return "   - " if v is None else f"{v:5.1f}"


def table():
    rows, dmax = load()
    widths = json.load(open(f"{OUT}/widths.json"))
    e1 = analyse(rows, "e1")
    partner = {(e["clip"], e["x"], e["y"]): e for e in e1["matched"]}
    used = {tuple(u) for u in e1["used"]}
    P = print
    P("PITCH TABLE (cell pitch-table). Belly-fur windows, 96x96 px, frames 0-80 of each clip.")
    P(EXPORT)
    P(ATT)
    P("pitch = strand spacing in px: E1 decides (RULE.txt), E5 is a second reading. F = flicker, A = amplitude of the")
    P(f"1-3 px band, from bandnoise.py itself (largest difference to this task's own sums: {dmax:.3f}).")
    P("luma = mean brightness of the window (0-255). '=' marks a window that has an equal-pitch window on the other side.")
    P("")
    P("clip                 attention  mode  window    E1 px  E5 px     F     A   F/A  luma")
    for r in rows:
        k = (r["clip"], r["x"], r["y"])
        mark = "=" if (k in partner or k in used) else " "
        P(f"{r['clip']:20s} {r['attention']:10s} {r['mode']:5s} {r['x']:3d},{r['y']:3d}  {fp(r['e1'])}{mark} {fp(r['e5'])}  "
          f"{r['F']:5.2f} {r['A']:5.2f}  {r['F'] / r['A']:.2f}  {r['luma']:4.0f}")
    P("")
    P("MATCHED FUR (cell matched-fur). Each window of ours against Chili's text-to-video windows of equal pitch (within 10%).")
    P(EXPORT)
    P(ATT)
    P("ours (dense)        window   pitch     F     A | Chili's (attention not known): windows clips  med F  med A |  r_F   r_A")
    for e in e1["matched"]:
        P(f"{e['clip']:18s} {e['x']:3d},{e['y']:3d}  {e['pitch']:5.1f} {e['F']:5.2f} {e['A']:5.2f} | {e['n']:38d} {e['clips']:5d}  "
          f"{e['cF']:5.2f}  {e['cA']:5.2f} | {e['rF']:4.2f}  {e['rA']:4.2f}")
    un = [r for r in rows if r["ours"] and (r["clip"], r["x"], r["y"]) not in partner]
    for r in un:
        P(f"{r['clip']:18s} {r['x']:3d},{r['y']:3d}  {fp(r['e1'])} {r['F']:5.2f} {r['A']:5.2f} | no Chili window of equal pitch")
    P("")
    P(line(e1, "E1 (decides)"))
    for k in "FA":
        P(f"  spread of {k} between equal-pitch windows on one side (larger / smaller, median): Chili clip against Chili clip "
          f"{e1['spread_chili_' + k]:.2f} ({e1['spread_chili_pairs']} pairs); ours seed 42 against seed 43 "
          + ("%.2f (%d pairs)" % (e1['spread_ours_' + k], e1['spread_ours_pairs']) if e1['spread_ours_pairs'] else "no pairs"))
    big = [k for k in "FA" if e1["matched"] and e1["spread_chili_" + k] and e1["spread_chili_" + k] - 1 >= e1["R_" + k] - 1]
    P("  spread against R-1: " + ("Chili's own spread is as large as R-1 for " + " and ".join(big) if big
                                  else "Chili's own spread is smaller than R-1 for F and A"))
    e5 = analyse(rows, "e5")
    P(line(e5, "E5 (second reading, decides nothing)"))
    for name, pick in (("image-started, r2v (listed apart)", lambda r: r["mode"] == "r2v"),
                       ("image-started, fl2v and i2v (listed apart)", lambda r: r["mode"] in ("fl2v", "i2v"))):
        P(line(analyse(rows, "e1", pick), name))
    P("")
    P("SIDE READINGS, not in the rule. They decide nothing; they say what the gap at equal pitch is made of.")
    P(EXPORT)
    P(ATT)
    lrows = [dict(r, F=100 * r["F"] / r["luma"], A=100 * r["A"] / r["luma"]) for r in rows]
    l1 = analyse(lrows, "e1")
    b1 = analyse(rows, "e1", same=lambda r, c: equal(r["luma"], c["luma"]))
    b0 = analyse(rows, "luma")
    P(line(l1, "F and A per unit of the window's brightness (x 100 / luma)", rule=False))
    P(line(b1, "equal pitch and equal brightness (both within 10%)", "at equal pitch and brightness", rule=False))
    P(line(b0, "equal brightness only (within 10%), any pitch", "at equal brightness", rule=False))
    ours_ = [r for r in rows if r["ours"]]
    chili_ = [r for r in rows if not r["ours"] and r["mode"] == "t2v"]
    mk = [r for r in chili_ if (r["clip"], r["x"], r["y"]) in used]
    m = lambda rs, f: med([f(r) for r in rs])  # noqa: E731
    P(f"brightness of the windows (luma, median): ours {m(ours_, lambda r: r['luma']):.0f}, Chili's equal-pitch windows "
      f"{m(mk, lambda r: r['luma']):.0f}, all Chili's text-to-video windows {m(chili_, lambda r: r['luma']):.0f}")
    P(f"flicker per unit of amplitude (F / A, median): ours {m(ours_, lambda r: r['F'] / r['A']):.2f}, Chili's equal-pitch windows "
      f"{m(mk, lambda r: r['F'] / r['A']):.2f}, all Chili's text-to-video windows {m(chili_, lambda r: r['F'] / r['A']):.2f}")
    lo = m(ours_, lambda r: r["luma"])
    hi = [r for r in chili_ if r["luma"] >= lo]
    P(f"Chili's text-to-video windows at least as bright as our median ({lo:.0f}): {len(hi)} windows in {len({r['clip'] for r in hi})} clips "
      f"({', '.join(sorted({r['clip'] for r in hi}))}), median F {m(hi, lambda r: r['F']):.2f}  A {m(hi, lambda r: r['A']):.2f}  "
      f"pitch {m(hi, lambda r: r['e1']):.1f} px; ours: median F {m(ours_, lambda r: r['F']):.2f}  A {m(ours_, lambda r: r['A']):.2f}  "
      f"pitch {m(ours_, lambda r: r['e1']):.1f} px")
    P("")
    P("SECOND STEP: strand pitch against the subject's size. width = the hedgehog's width in px at its widest, spines in,")
    P("arms out, frame 0 (an AI look on stills at 1/3 size, about +-10%). pitch = median over the clip's windows.")
    P("clip                 attention  width  E1 px  E5 px  E1/width  E5/width")
    pw = {}
    for tag in dict.fromkeys(r["clip"] for r in rows):
        rs = [r for r in rows if r["clip"] == tag]
        if rs[0]["mode"] != "t2v" or not widths.get(tag):
            continue
        p1, p5 = med([r["e1"] for r in rs if r["e1"]]), med([r["e5"] for r in rs if r["e5"]])
        p1x = med([r["e1"] for r in rs if r["e1"] and r["e1"] >= 4])
        pw[tag] = (p1 / widths[tag], p5 / widths[tag], p1x / widths[tag])
        P(f"{tag:20s} {rs[0]['attention']:10s} {widths[tag]:5d}  {p1:5.1f}  {p5:5.1f}    {p1 / widths[tag]:.4f}    {p5 / widths[tag]:.4f}")
    res = {}
    for i, est in enumerate(("E1", "E5", "E1 without the two 2.9 px readings of ours")):
        o = med([v[i] for t, v in pw.items() if t.startswith("ours")])
        c = med([v[i] for t, v in pw.items() if not t.startswith("ours")])
        res[est] = c / o
        say = ("the pitch difference is the subject's size" if abs(c / o - 1) <= 0.15 else
               "Chili's strands are coarser at equal subject size" if c > o else "Chili's strands are finer at equal subject size")
        P(f"{est}: pitch / width, median: ours {o:.4f}, Chili's {c:.4f}, Chili's / ours {c / o:.2f} -> {say}")
    wo = med([widths[t] for t in pw if t.startswith("ours")])
    wc = med([widths[t] for t in pw if not t.startswith("ours")])
    P(f"subject width, median: ours {wo:.0f} px, Chili's {wc:.0f} px, Chili's / ours {wc / wo:.2f}")
    keep = ("est", "G_F", "G_A", "R_F", "R_A", "n_ours", "n_chili", "n_chili_clips", "ours_windows", "chili_windows",
            "spread_chili_F", "spread_chili_A", "spread_ours_F", "spread_ours_A", "ours_pitch", "chili_pitch")
    json.dump({"e1": {k: e1[k] for k in keep}, "verdict": verdict(e1), "e5": {k: e5[k] for k in keep}, "verdict_e5": verdict(e5),
               "per_brightness": {k: l1[k] for k in keep[:8]}, "equal_pitch_and_brightness": {k: b1[k] for k in keep[:8]},
               "equal_brightness_only": {k: b0[k] for k in keep[:8]}, "pitch_over_width_chili_over_ours": res,
               "width_chili_over_ours": wc / wo, "bandnoise_max_diff": dmax, "matched": e1["matched"], "used": e1["used"]},
              open(f"{OUT}/verdict.json", "w"), indent=1)


def sheet():
    import numpy as np
    from PIL import Image, ImageDraw

    from pitch1068 import SEG, WIN, frames
    rows, _ = load()
    e1 = analyse(rows, "e1")
    used = {tuple(u) for u in e1["used"]}
    show = [r for r in rows if r["ours"]] + sorted((r for r in rows if (r["clip"], r["x"], r["y"]) in used), key=lambda r: r["e1"])
    path = {c[0]: c[4] for c in clips()}
    cache, tiles = {}, []
    for r in show:
        if r["clip"] not in cache:
            cache = {r["clip"]: frames(path[r["clip"]])[:SEG]}
        g = cache[r["clip"]][:, r["y"]:r["y"] + WIN, r["x"]:r["x"] + WIN]
        t = Image.new("L", (196, 2 * WIN + 2 * SEG + 44), 40)
        t.paste(Image.fromarray(g[40]).resize((2 * WIN, 2 * WIN), Image.NEAREST), (0, 40))
        t.paste(Image.fromarray(np.ascontiguousarray(g[:, WIN // 2, :])).resize((2 * WIN, 2 * SEG), Image.NEAREST), (0, 44 + 2 * WIN))
        d = ImageDraw.Draw(t)
        d.text((2, 1), f"{r['clip']} {r['x']},{r['y']}", fill=255)
        d.text((2, 13), f"{r['attention']}; pitch {fp(r['e1']).strip()} px", fill=255)
        d.text((2, 25), f"F {r['F']:.2f}  A {r['A']:.2f}  luma {r['luma']:.0f}", fill=255)
        tiles.append(t)
    cols = 8
    n_ours = sum(r["ours"] for r in show)
    grid = [tiles[:n_ours]] + [tiles[i:i + cols] for i in range(n_ours, len(tiles), cols)]
    th = tiles[0].height
    im = Image.new("L", (cols * 196, 28 + len(grid) * th), 40)
    ImageDraw.Draw(im).text((2, 2), "Task 1068. Row 1: our belly-fur windows (dense attention; x264 crf 17 export). Rows below: Chili's "
                            "text-to-video windows of equal strand pitch (attention not known; Chili's own files), by pitch.", fill=255)
    ImageDraw.Draw(im).text((2, 14), "Each tile: the 96x96 window at frame 40 (gray, 2x) and below it one pixel row of the window "
                            "over frames 0-80 (time runs down): broken vertical streaks = flicker.", fill=255)
    for j, row in enumerate(grid):
        for i, t in enumerate(row):
            im.paste(t, (i * 196, 28 + j * th))
    im.save(f"{OUT}/matched.png")
    print(f"{OUT}/matched.png", im.size)


def brief():
    """One row a clip, for the written answer."""
    rows, _ = load()
    e1 = analyse(rows, "e1")
    hit = {(e["clip"], e["x"], e["y"]) for e in e1["matched"]} | {tuple(u) for u in e1["used"]}
    print("clip               attention  mode  windows  pitch px   med F  med A  luma  windows with an equal-pitch partner")
    for tag in dict.fromkeys(r["clip"] for r in rows):
        rs = [r for r in rows if r["clip"] == tag]
        ps = [r["e1"] for r in rs if r["e1"]]
        n = sum((r["clip"], r["x"], r["y"]) in hit for r in rs)
        print(f"{tag:18s} {rs[0]['attention']:10s} {rs[0]['mode']:5s} {len(rs):4d}    {min(ps):4.1f}-{max(ps):4.1f}  {med([r['F'] for r in rs]):5.2f}  "
              f"{med([r['A'] for r in rs]):5.2f}  {med([r['luma'] for r in rs]):4.0f}  "
              + (str(n) if rs[0]["ours"] or rs[0]["mode"] == "t2v" else "image-started: listed apart"))


if __name__ == "__main__":
    {"table": table, "sheet": sheet, "brief": brief}[sys.argv[1]]()

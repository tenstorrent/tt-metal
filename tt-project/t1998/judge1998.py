#!/usr/bin/env python3
"""Task 1998: the written pass/miss lines of NOTES.md applied to one cell's rows, mechanically (no clip is opened).

python3 judge1998.py CELL [--vb-left GLOB] [--vb-right GLOB] [--forwards] [--data DIR]
Reads DIR/read/CELL/rows-CELL.jsonl (pic1998.py), flk-CELL.jsonl when there (common-mask still-pixel flicker) and the
`VB {json}` lines of the score logs (default DIR/score/*CELL-<side>-s<seed>.log, CPU logs left out). Left = the
reference (switch off, or 8 + 3), right = the arm. 'within the seed spread' is read per seed: the arm's value minus the
reference's, against the reference's SD over the seeds (sample SD, 3 seeds), in the direction that is worse.
--forwards adds the lines of the web default forwards read (last-frame PSNR within 0.5 dB, head shift within 1.0)."""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("cell"); ap.add_argument("--vb-left"); ap.add_argument("--vb-right")
ap.add_argument("--forwards", action="store_true"); ap.add_argument("--data", default="/home/smarton/fasth3/data/t1998")
a = ap.parse_args()
D = Path(a.data)
rows = [json.loads(l) for l in open(D / "read" / a.cell / ("rows-%s.jsonl" % a.cell))]
L, R = rows[0]["names"]
seeds = [r["tag"].rsplit("-s", 1)[1] for r in rows]
miss = []


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def f(v, n=3):
    return "-" if v is None else ("%." + str(n) + "f") % v


def line(name, lv, rv, worse, n=2, bar=None, note=""):
    """worse: +1 a higher arm value is worse, -1 a lower one, 0 either way. bar: None = the reference's seed SD."""
    b = sd(lv) if bar is None else bar
    d = [y - x for x, y in zip(lv, rv)]
    bad = [s for s, x in zip(seeds, d) if (x * worse > b + 1e-9 if worse else abs(x) > b + 1e-9)]
    v = "pass" if not bad else "MISS s" + ",s".join(bad)
    if bad:
        miss.append("%s (%s)" % (name, ", ".join("s%s %+.*f" % (s, n, x) for s, x in zip(seeds, d) if s in bad)))
    print("%-22s %s: %s | %s: %s | diff %s | bar %s%s | %s" % (
        name, L, " ".join(f(x, n) for x in lv), R, " ".join(f(x, n) for x in rv), " ".join("%+.*f" % (n, x) for x in d),
        f(b, n), note, v))


# VBench
def vb(side, pat):
    out = {}
    for s in seeds:
        for p in sorted(glob.glob(pat.replace("%s", s) if pat else str(D / "score" / ("*%s-%s-s%s.log" % (a.cell, side, s))))):
            if Path(p).name.startswith("cpu"):
                continue
            for l in open(p, errors="replace"):
                if "VB {" in l:
                    out[s] = json.loads(l[l.index("VB {") + 3:])
    return out


vl, vr = vb(L, a.vb_left), vb(R, a.vb_right)
if len(vl) == len(seeds) == len(vr):
    for dim in ("subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality"):
        x, y = [vl[s][dim] for s in seeds], [vr[s][dim] for s in seeds]
        mx, my, bar = st.mean(x), st.mean(y), st.mean(x) - sd(x)
        v = "pass" if my >= bar - 1e-12 else "MISS"
        near = " NEAR (within 0.002 of its bar: CPU rescore)" if abs(my - bar) < 0.002 and sd(x) > 0 else ""
        if v == "MISS":
            miss.append("VBench %s (%s %.4f under bar %.4f)" % (dim, R, my, bar))
        print("VB %-23s %s mean %.4f sd %.4f | %s mean %.4f | bar %.4f | %s%s  [%s]" % (
            dim, L, mx, sd(x), R, my, bar, v, near, vl[seeds[0]].get("backend", "?")))
else:
    print("VB rows: %s %d, %s %d of %d seeds: not judged" % (L, len(vl), R, len(vr), len(seeds)))

# background swim
sw = [r["bg"]["left"]["swim_mean"] for r in rows]
ratio = [r["bg"]["ratio_mean"] for r in rows]
spread = sd(sw) / st.mean(sw)
lo, hi = 1 - 2 * spread, min(1 + 2 * spread, 1.25)
bad = [s for s, x in zip(seeds, ratio) if x > hi]
low = [s for s, x in zip(seeds, ratio) if x < lo]
print("background ratio %s/%s: %s | %s swim %s (SD/mean %.3f) | band %.3f-%.3f | %s%s%s" % (
    R, L, " ".join(f(x) for x in ratio), L, " ".join(f(x, 4) for x in sw), spread, lo, hi,
    "pass" if not bad else "MISS s" + ",s".join(bad), " (below the band, less swim: s%s)" % ",s".join(low) if low else "",
    "" if all(r["bg"]["valid"] for r in rows) else " NOT VALID on a seed"))
if bad:
    miss.append("background swim (s%s over %.3f)" % (",s".join(bad), hi))

# still-pixel flicker
line("flicker h3 (own mask)", [r[L]["flicker"] for r in rows], [r[R]["flicker"] for r in rows], +1, 3)
fp = D / "read" / a.cell / ("flk-%s.jsonl" % a.cell)
if fp.exists():
    fk = {json.loads(l)["tag"]: json.loads(l) for l in open(fp)}
    c = [fk[r["tag"]]["common"] for r in rows]
    line("flicker common mask", [x[0] for x in c], [x[1] for x in c], +1, 3)
line("flick1923 still quarter", [r[L]["flick1923"]["still_quarter"] for r in rows],
     [r[R]["flick1923"]["still_quarter"] for r in rows], +1, 3)

# detail, hair, luma at the frames
pic = rows[0][L].get("luma_fit") is not None
for fr in ("0", "8", "24", "120"):
    line("lap f" + fr, [r[L]["lap"][fr] for r in rows], [r[R]["lap"][fr] for r in rows], -1, 1)
    if pic and rows[0][L].get("bands"):
        line("hair share f" + fr, [r[L]["bands"][fr]["hair"] for r in rows], [r[R]["bands"][fr]["hair"] for r in rows], -1, 3)
    else:
        line("hair abs f" + fr, [r[L]["bands_abs"][fr]["hair"] for r in rows], [r[R]["bands_abs"][fr]["hair"] for r in rows], -1, 2)
    if pic:
        line("|luma - picture| f" + fr, [abs(r[L]["luma_fit"][fr]) for r in rows], [abs(r[R]["luma_fit"][fr]) for r in rows], +1, 2)
    else:
        line("luma f" + fr, [r[L]["luma_mean"][fr] for r in rows], [r[R]["luma_mean"][fr] for r in rows], 0, 2)

# last frame against the last picture, head shift
if all(r[L].get("last_vs_pic") and r[R].get("last_vs_pic") for r in rows):
    line("last frame PSNR", [r[L]["last_vs_pic"]["psnr_y"] for r in rows], [r[R]["last_vs_pic"]["psnr_y"] for r in rows], -1, 2,
         bar=0.5 if a.forwards else None, note=" (0.5 dB)" if a.forwards else "")
hs = lambda x: max(abs(x["luma_delta"][k]) for k in ("1", "2", "4", "8"))
if all(r[L].get("luma_delta") and r[R].get("luma_delta") for r in rows):
    line("head shift f1-8", [hs(r[L]) for r in rows], [hs(r[R]) for r in rows], +1, 2, bar=1.0 if a.forwards else None,
         note=" (1.0 grey level)" if a.forwards else "")

# sound
if all(r[L].get("sound") and r[R].get("sound") for r in rows):
    line("loudness LUFS", [r[L]["sound"]["lufs"] for r in rows], [r[R]["sound"]["lufs"] for r in rows], 0, 2, bar=1.0, note=" (1 LU)")
    cl = [(r[L]["sound"]["clip_share"], r[R]["sound"]["clip_share"]) for r in rows]
    new = [s for s, (x, y) in zip(seeds, cl) if y > 0 and x == 0]
    print("clipping share %s: %s | %s: %s | peak %s | %s" % (
        L, " ".join("%.1e" % x for x, _ in cl), R, " ".join("%.1e" % y for _, y in cl),
        " ".join("%.3f/%.3f" % (r[L]["sound"]["peak"], r[R]["sound"]["peak"]) for r in rows),
        "pass" if not new else "MISS s" + ",s".join(new)))
    if new:
        miss.append("new clipping (s%s)" % ",s".join(new))

# first pass
print("first pass: PSNR %s (worst frame %s) | PCC %s | audio cosine %s" % (
    " / ".join(f(r["pair"]["psnr_mean"], 2) for r in rows), " / ".join(str(r["pair"]["worst_frame"]) for r in rows),
    " / ".join(f(r["pair"]["pcc"], 4) for r in rows), " / ".join(f(r["pair"].get("audio_cosine"), 2) for r in rows)))
print("MISSES by the written lines (look not included): %s" % ("; ".join(miss) if miss else "none"))

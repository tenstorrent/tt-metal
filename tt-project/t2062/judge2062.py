#!/usr/bin/env python3
"""Task 2062: the written pass/miss lines of NOTES.md applied to one cell's rows, mechanically (no clip is opened).

python3 judge2062.py CELL [--vb-left GLOB] [--vb-right GLOB] [--forwards] [--data DIR]
Reads DIR/read/CELL/rows-CELL.jsonl (pic2062.py), flk-CELL.jsonl when there (common-mask still-pixel flicker) and the
`VB {json}` lines of the score logs (default DIR/score/*CELL-<side>-s<seed>.log, CPU logs left out). Left = the
reference (switch off, or 8 + 3), right = the arm. 'within the seed spread' is read per seed: the arm's value minus the
reference's, against the reference's SD over the seeds (sample SD, 3 seeds), in the direction that is worse.
--forwards adds the lines of the web default forwards read (last-frame PSNR within 0.5 dB, head shift within 1.0).
Task 2062 (NOTES.md 'Rule'): CELL = the arm (small03, ssmall, scard), left = srv of the same job. Lines of the Rule are
judged; imaging quality and 'flicker common mask' are rows beside them and decide nothing. The end prints the Rule's
counting (HOLD / letter miss / miss) of the mechanical lines; the look is not in it. A CPU rescore is read with
--vb-left / --vb-right on its own logs (dimensions a log lacks are left out)."""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("cell"); ap.add_argument("--vb-left"); ap.add_argument("--vb-right")
ap.add_argument("--forwards", action="store_true"); ap.add_argument("--data", default="/home/smarton/fasth3/data/t2062")
a = ap.parse_args()
D = Path(a.data)
rows = [json.loads(l) for l in open(D / "read" / a.cell / ("rows-%s.jsonl" % a.cell))]
L, R = rows[0]["names"]
seeds = [r["tag"].rsplit("-s", 1)[1] for r in rows]
miss = []
count = []  # (line, {seed or 'mean': miss / bar}): the Rule's counting
open_ = []  # what keeps the count from standing: a line not read, a CPU rescore due


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def f(v, n=3):
    return "-" if v is None else ("%." + str(n) + "f") % v


def line(name, lv, rv, worse, n=2, bar=None, note="", rule=True):
    """worse: +1 a higher arm value is worse, -1 a lower one, 0 either way. bar: None = the reference's seed SD.
    rule=False: a row beside the Rule's lines, printed and never counted."""
    b = sd(lv) if bar is None else bar
    d = [y - x for x, y in zip(lv, rv)]
    bad = [s for s, x in zip(seeds, d) if (x * worse > b + 1e-9 if worse else abs(x) > b + 1e-9)]
    v = "pass" if not bad else "MISS s" + ",s".join(bad)
    if not rule:
        v = "row, not a line of the Rule" + (" (over that bar: s%s)" % ",s".join(bad) if bad else "")
    elif bad:
        q = {s: abs(x) / b if b > 0 else float("inf") for s, x in zip(seeds, d) if s in bad}
        miss.append("%s (%s; bar %s)" % (name, ", ".join("s%s %+.*f = %.2fx" % (s, n, x, q[s]) for s, x in zip(seeds, d) if s in bad), f(b, n)))
        count.append((name, q))
    print("%-22s %s: %s | %s: %s | diff %s | bar %s%s | %s" % (
        name, L, " ".join(f(x, n) for x in lv), R, " ".join(f(x, n) for x in rv), " ".join("%+.*f" % (n, x) for x in d),
        f(b, n), note, v))


# VBench
def vb(side, pat):
    out = {}
    for s in seeds:
        for p in sorted(glob.glob(pat.replace("%s", s) if pat else str(D / "score" / ("*%s-%s-s%s.log" % (a.cell, side, s))))):
            if not pat and Path(p).name.startswith("cpu"):
                continue
            for l in open(p, errors="replace"):
                if "VB {" in l:
                    out[s] = json.loads(l[l.index("VB {") + 3:])
                elif l.startswith("CPU-RESCORE"):
                    open_.append("%s s%s: the device scorer asks a CPU rescore (dynamic degree near its flip)" % (side, s))
    return out


RULE_VB = ("subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree")  # imaging quality: a row
vl, vr = vb(L, a.vb_left), vb(R, a.vb_right)
if len(vl) == len(seeds) == len(vr):
    back = "/".join(sorted({v.get("backend", "cpu") for v in list(vl.values()) + list(vr.values())}))
    if "/" in back:
        open_.append("VBench rows of two backends (%s): score both sides on one" % back)
    for dim in RULE_VB + ("imaging_quality",):
        if any(dim not in v[s] for v in (vl, vr) for s in seeds):
            if dim in RULE_VB:
                open_.append("VBench %s not in these logs" % dim)
            continue
        x, y = [vl[s][dim] for s in seeds], [vr[s][dim] for s in seeds]
        mx, my, bar = st.mean(x), st.mean(y), st.mean(x) - sd(x)
        v = "pass" if my >= bar - 1e-12 else "MISS"
        near = " NEAR (within 0.002 of its bar: CPU rescore)" if abs(my - bar) < 0.002 and sd(x) > 0 else ""
        if dim not in RULE_VB:
            v, near = "row, not a line of the Rule" + (" (under that bar)" if v == "MISS" else ""), ""
        if v == "MISS":
            q = (mx - my) / sd(x) if sd(x) > 0 else float("inf")
            miss.append("VBench %s (%s %.4f under bar %.4f: drop %.4f = %.2fx as served's SD %.4f)" % (dim, R, my, bar, mx - my, q, sd(x)))
            count.append(("VBench " + dim, {"mean": q}))
        if near and "device" in back:
            open_.append("VBench %s within 0.002 of its bar on the device backend: CPU rescore" % dim)
        print("VB %-23s %s mean %.4f sd %.4f | %s mean %.4f | bar %.4f | %s%s  [%s]" % (
            dim, L, mx, sd(x), R, my, bar, v, near, back))
else:
    print("VB rows: %s %d, %s %d of %d seeds: not judged" % (L, len(vl), R, len(vr), len(seeds)))
    open_.append("VBench not judged (%s %d, %s %d of %d seeds scored)" % (L, len(vl), R, len(vr), len(seeds)))

# background swim
sw = [r["bg"]["left"]["swim_mean"] for r in rows]
ratio = [r["bg"]["ratio_mean"] for r in rows]
spread = sd(sw) / st.mean(sw)
lo, hi = 1 - 2 * spread, min(1 + 2 * spread, 1.25)
bad = [s for s, x in zip(seeds, ratio) if x > hi]
low = [s for s, x in zip(seeds, ratio) if x < lo]
# the Rule: 'inside 1 +- twice as served's seed spread, never over 1.25'; outside on any seed, either side, is a miss
print("background ratio %s/%s: %s | %s swim %s (SD/mean %.3f) | band %.3f-%.3f | %s%s%s" % (
    R, L, " ".join(f(x, 3) for x in ratio), L, " ".join(f(x, 4) for x in sw), spread, lo, hi,
    "pass" if not bad + low else "MISS s" + ",s".join(sorted(bad + low)),
    " (below the band, less swim: s%s)" % ",s".join(low) if low else "",
    "" if all(r["bg"]["valid"] for r in rows) else " NOT VALID on a seed"))
bgmiss = ", ".join(["s%s %.3f over %.3f (%.2fx the limit)" % (s, x, hi, x / hi) for s, x in zip(seeds, ratio) if s in bad] +
                   ["s%s %.3f under %.3f (less swim)" % (s, x, lo) for s, x in zip(seeds, ratio) if s in low])
if bgmiss:
    miss.append("background ratio (%s)" % bgmiss)
if not all(r["bg"]["valid"] for r in rows):
    open_.append("background stability not valid on a seed")

# still-pixel flicker
line("flicker h3 (own mask)", [r[L]["flicker"] for r in rows], [r[R]["flicker"] for r in rows], +1, 3)
fp = D / "read" / a.cell / ("flk-%s.jsonl" % a.cell)
if fp.exists():
    fk = {json.loads(l)["tag"]: json.loads(l) for l in open(fp)}
    c = [fk[r["tag"]]["common"] for r in rows]
    line("flicker common mask", [x[0] for x in c], [x[1] for x in c], +1, 3, rule=False)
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
    line("|luma - last pic| last", [abs(r[L]["luma_fit"]["last"]) for r in rows], [abs(r[R]["luma_fit"]["last"]) for r in rows], +1, 2)
    line("last frame PSNR", [r[L]["last_vs_pic"]["psnr_y"] for r in rows], [r[R]["last_vs_pic"]["psnr_y"] for r in rows], -1, 2,
         bar=0.5 if a.forwards else None, note=" (0.5 dB)" if a.forwards else "")
else:
    open_.append("last frame against the last picture not read")
hs = lambda x: max(abs(x["luma_delta"][k]) for k in ("1", "2", "4", "8"))
if all(r[L].get("luma_delta") and r[R].get("luma_delta") for r in rows):
    line("head shift f1-8", [hs(r[L]) for r in rows], [hs(r[R]) for r in rows], +1, 2, bar=1.0 if a.forwards else None,
         note=" (1.0 grey level)" if a.forwards else "")
else:
    open_.append("head shift not read")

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
        count.append(("new clipping", {s: float("inf") for s in new}))
else:
    open_.append("sound not read")

# first pass
print("first pass: PSNR %s (worst frame %s) | PCC %s | audio cosine %s" % (
    " / ".join(f(r["pair"]["psnr_mean"], 2) for r in rows), " / ".join(str(r["pair"]["worst_frame"]) for r in rows),
    " / ".join(f(r["pair"]["pcc"], 4) for r in rows), " / ".join(f(r["pair"].get("audio_cosine"), 2) for r in rows)))
print("MISSES by the written lines (look not included): %s" % ("; ".join(miss) if miss else "none"))

# the Rule's counting (message id 6722): a miss on more than one seed, or at 1.5 times its bar or more, turns the arm's
# lines to missed; one seed under 1.5 times its bar is a letter miss; background outside its limits on any seed is a miss.
# A VBench line is a mean over the seeds, so its miss has no single seed: counted as a miss.
full = ["background ratio: " + bgmiss] if bgmiss else []
letter = []
for name, q in count:
    t = "%s: %s" % (name, ", ".join("%s %.2fx its bar" % ("the seeds' mean" if s == "mean" else "s" + s, x) for s, x in q.items()))
    (full if "mean" in q or len(q) > 1 or max(q.values()) >= 1.5 else letter).append(t)
print("COUNT by the Rule (mechanical lines; the look is the worker's and a look miss on any seed is a miss): %s" % (
    "MISSED" if full else "HOLD with %d letter miss(es)" % len(letter) if letter else "HOLD"))
for k, v in (("miss", full), ("letter miss (one seed, under 1.5x its bar)", letter), ("NOT FINAL", sorted(set(open_)))):
    for t in v:
        print("  %s: %s" % (k, t))

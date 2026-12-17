#!/usr/bin/env python3
"""Task 2054: the pass line of NOTES.md (lines 44-64) applied to one arm's rows, mechanically (no clip is opened).

python3 judge2054.py ARM [--vb-left PATTERN] [--vb-right PATTERN] [--data DIR]
ARM = off or ov64 (right); left = srv of the same job, same seed, noise and pictures. Reads DIR/read/ARM/rows-ARM.jsonl
(pic2054.py), flk-ARM.jsonl when there (common-mask still-pixel flicker, a row) and the `VB {json}` lines of the score
logs (default DIR/score/j1-<side>-s<seed>.log; a pattern has %s for the seed). 'within the seed spread' is read per
seed: the arm's value minus as served's, against as served's SD over the seeds (sample SD, 3 seeds), in the direction
that is worse. A CPU rescore is read with --vb-left / --vb-right on its own logs (dimensions a log lacks are left out).

Prints every row, then one LINE per bullet of the pass line (the row nearest its bar with its per-seed values, the bar,
hold or MISS), then the verdict. Against judge2040.py (task 2040's reader of the same bars):
- last-frame PSNR is always judged within 0.5 dB a seed and the head shift within 1.0 grey level (2040's reader took
  those two bars only with --forwards and as served's seed SD without it; --forwards is still taken and changes nothing);
- the verdict: an arm passes only when every line holds on every seed. Message id 6722's counting (one seed under 1.5
  times its bar = a letter miss) is printed beside each miss with its bar and ratio and decides nothing (2040's reader
  let 'HOLD with letter misses' stand);
- the default data folder and score logs are this task's; the words are hold / MISS.
Imaging quality and 'flicker common mask' are rows beside the lines and decide nothing ('flick1923 still quarter' is
the pass line's still-quarter line, as task 2040's bars name it). The look (line 9) is the worker's."""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("--vb-left")
ap.add_argument("--vb-right")
ap.add_argument("--forwards", action="store_true")
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2054")
a = ap.parse_args()
D = Path(a.data)
rows = [json.loads(l) for l in open(D / "read" / a.cell / ("rows-%s.jsonl" % a.cell)) if l.strip()]
L, R = rows[0]["names"]
seeds = [r["tag"].rsplit("-s", 1)[1] for r in rows]
INF = float("inf")
BULLETS = (
    (1, "VBench subject, background, motion (arm mean not under as served's mean - seed SD)"),
    (2, "dynamic degree (arm mean not under as served's mean - seed SD)"),
    (3, "background stability (ratio per seed inside 1 +- 2 x SD/mean, never over 1.25)"),
    (4, "still-pixel flicker, own mask, and still-quarter flicker (not above as served + seed SD)"),
    (5, "detail and hair band at frames 0/8/24/120 (not below as served - seed SD)"),
    (6, "luma against the pictures (offset not above as served's + seed SD; last-frame PSNR within 0.5 dB)"),
    (7, "head shift in frames 1-8 (not above as served's + 1.0 grey level)"),
    (8, "sound (loudness within 1 LU a seed, no new clipping)"),
)
got = {
    k: [] for k, _ in BULLETS
}  # bullet -> its rows: name, text, q = {seed or 'mean': miss / bar}, near = worst / bar
open_ = []  # what keeps the verdict from standing: a line not read, a CPU rescore due


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def f(v, n=3):
    return "-" if v is None else ("%." + str(n) + "f") % v


def count(q):
    """Message id 6722's counting of one missed row: reported beside the miss, decides nothing."""
    if "mean" in q or len(q) > 1 or max(q.values()) >= 1.5:
        return "by message id 6722 a miss"
    return "by message id 6722 a letter miss: one seed, under 1.5x its bar"


def verdict(q):
    if not q:
        return "hold"
    return "MISS %s (%s)" % (
        ", ".join("%s %.2fx its bar" % ("the seeds' mean" if s == "mean" else "s" + s, x) for s, x in q.items()),
        count(q),
    )


def line(bullet, name, lv, rv, worse, n=2, bar=None, note=""):
    """worse: +1 a higher arm value is worse, -1 a lower one, 0 either way. bar: None = as served's seed SD.
    bullet 0: a row beside the lines, printed and never judged."""
    b = sd(lv) if bar is None else bar
    d = [y - x for x, y in zip(lv, rv)]
    over = [x * worse if worse else abs(x) for x in d]  # how far on the worse side
    q = {s: (x / b if b > 0 else INF) for s, x in zip(seeds, over) if x > b + 1e-9}
    txt = "%s: %s | %s: %s | diff %s | bar %s%s" % (
        L,
        " ".join(f(x, n) for x in lv),
        R,
        " ".join(f(x, n) for x in rv),
        " ".join("%+.*f" % (n, x) for x in d),
        f(b, n),
        note,
    )
    if bullet:
        got[bullet].append(
            {"name": name, "txt": txt, "q": q, "near": max(over) / b if b > 0 else (INF if max(over) > 1e-9 else 0.0)}
        )
        v = verdict(q)
    else:
        v = "row, not a line" + (" (over that bar: s%s)" % ",s".join(q) if q else "")
    print("%-22s %s | %s" % (name, txt, v))


# VBench
def vb(side, pat):
    out = {}
    for s in seeds:
        for p in sorted(glob.glob(pat.replace("%s", s) if pat else str(D / "score" / ("j1-%s-s%s.log" % (side, s))))):
            for l in open(p, errors="replace"):
                if "VB {" in l:
                    out[s] = json.loads(l[l.index("VB {") + 3 :])
                elif l.startswith("CPU-RESCORE"):
                    open_.append(
                        "%s s%s: the device scorer asks a CPU rescore (dynamic degree near its flip)" % (side, s)
                    )
    return out


RULE_VB = {
    "subject_consistency": 1,
    "background_consistency": 1,
    "motion_smoothness": 1,
    "dynamic_degree": 2,
}  # imaging quality: a row
vl, vr = vb(L, a.vb_left), vb(R, a.vb_right)
if len(vl) == len(seeds) == len(vr):
    back = "/".join(sorted({v.get("backend", "cpu") for v in list(vl.values()) + list(vr.values())}))
    if "/" in back:
        open_.append("VBench rows of two backends (%s): score both sides on one" % back)
    for dim in tuple(RULE_VB) + ("imaging_quality",):
        if any(dim not in v[s] for v in (vl, vr) for s in seeds):
            if dim in RULE_VB:
                open_.append("VBench %s not in these logs" % dim)
            continue
        x, y = [vl[s][dim] for s in seeds], [vr[s][dim] for s in seeds]
        mx, my, bar = st.mean(x), st.mean(y), st.mean(x) - sd(x)
        q = {} if my >= bar - 1e-12 else {"mean": (mx - my) / sd(x) if sd(x) > 0 else INF}
        near = (
            " NEAR (within 0.002 of its bar: CPU rescore)"
            if abs(my - bar) < 0.002 and sd(x) > 0 and dim in RULE_VB
            else ""
        )
        txt = "%s: %s mean %.4f sd %.4f | %s: %s mean %.4f | bar %.4f  [%s]" % (
            L,
            " ".join(f(v, 4) for v in x),
            mx,
            sd(x),
            R,
            " ".join(f(v, 4) for v in y),
            my,
            bar,
            back,
        )
        if dim in RULE_VB:
            got[RULE_VB[dim]].append(
                {
                    "name": "VBench " + dim,
                    "txt": txt + near,
                    "q": q,
                    "near": (mx - my) / sd(x) if sd(x) > 0 else (INF if q else 0.0),
                }
            )
            v = verdict(q)
            if near and "device" in back:
                open_.append("VBench %s within 0.002 of its bar on the device backend: CPU rescore" % dim)
        else:
            v = "row, not a line" + (" (under that bar)" if q else "")
        print("VB %-23s %s | %s%s" % (dim, txt, v, near))
else:
    print("VB rows: %s %d, %s %d of %d seeds: not judged" % (L, len(vl), R, len(vr), len(seeds)))
    open_.append("VBench not judged (%s %d, %s %d of %d seeds scored)" % (L, len(vl), R, len(vr), len(seeds)))

# background swim: inside 1 +- twice as served's seed spread, never over 1.25; outside on any seed, either side, is a miss
sw = [r["bg"]["left"]["swim_mean"] for r in rows]
ratio = [r["bg"]["ratio_mean"] for r in rows]
spread = sd(sw) / st.mean(sw)
lo, hi = 1 - 2 * spread, min(1 + 2 * spread, 1.25)
q = {
    s: (x / hi if x > hi else INF if x <= 0 else lo / x) for s, x in zip(seeds, ratio) if x > hi or x < lo
}  # ratio to the limit passed
low = [s for s, x in zip(seeds, ratio) if x < lo]
txt = "ratio %s/%s: %s | %s swim %s (SD/mean %.3f) | band %.3f-%.3f%s%s" % (
    R,
    L,
    " ".join(f(x, 3) for x in ratio),
    L,
    " ".join(f(x, 4) for x in sw),
    spread,
    lo,
    hi,
    " (below the band, less swim: s%s)" % ",s".join(low) if low else "",
    "" if all(r["bg"]["valid"] for r in rows) else " NOT VALID on a seed",
)
bgq = dict(q)
if q:
    bgv = "MISS %s (the background: a miss on any seed, no letter miss)" % ", ".join(
        "s%s %.2fx the limit" % (s, x) for s, x in q.items()
    )
else:
    bgv = "hold"
got[3].append({"name": "background", "txt": txt, "q": q, "near": 0.0, "v": bgv})
print("%-22s %s | %s" % ("background", txt, bgv))
if not all(r["bg"]["valid"] for r in rows):
    open_.append("background stability not valid on a seed")

# still-pixel flicker
line(4, "flicker h3 (own mask)", [r[L]["flicker"] for r in rows], [r[R]["flicker"] for r in rows], +1, 3)
fp = D / "read" / a.cell / ("flk-%s.jsonl" % a.cell)
if fp.exists():
    fk = {json.loads(l)["tag"]: json.loads(l) for l in open(fp) if l.strip()}
    c = [fk[r["tag"]]["common"] for r in rows]
    line(0, "flicker common mask", [x[0] for x in c], [x[1] for x in c], +1, 3)
line(
    4,
    "flick1923 still quarter",
    [r[L]["flick1923"]["still_quarter"] for r in rows],
    [r[R]["flick1923"]["still_quarter"] for r in rows],
    +1,
    3,
)

# detail, hair, luma at the frames
pic = rows[0][L].get("luma_fit") is not None
for fr in ("0", "8", "24", "120"):
    line(5, "lap f" + fr, [r[L]["lap"][fr] for r in rows], [r[R]["lap"][fr] for r in rows], -1, 1)
    if pic and rows[0][L].get("bands"):
        line(
            5,
            "hair share f" + fr,
            [r[L]["bands"][fr]["hair"] for r in rows],
            [r[R]["bands"][fr]["hair"] for r in rows],
            -1,
            3,
        )
    else:
        line(
            5,
            "hair abs f" + fr,
            [r[L]["bands_abs"][fr]["hair"] for r in rows],
            [r[R]["bands_abs"][fr]["hair"] for r in rows],
            -1,
            2,
        )
    if pic:
        line(
            6,
            "|luma - picture| f" + fr,
            [abs(r[L]["luma_fit"][fr]) for r in rows],
            [abs(r[R]["luma_fit"][fr]) for r in rows],
            +1,
            2,
        )
    else:
        line(6, "luma f" + fr, [r[L]["luma_mean"][fr] for r in rows], [r[R]["luma_mean"][fr] for r in rows], 0, 2)

# last frame against the last picture, head shift
if all(r[L].get("last_vs_pic") and r[R].get("last_vs_pic") for r in rows):
    line(
        6,
        "|luma - last pic| last",
        [abs(r[L]["luma_fit"]["last"]) for r in rows],
        [abs(r[R]["luma_fit"]["last"]) for r in rows],
        +1,
        2,
    )
    line(
        6,
        "last frame PSNR",
        [r[L]["last_vs_pic"]["psnr_y"] for r in rows],
        [r[R]["last_vs_pic"]["psnr_y"] for r in rows],
        -1,
        2,
        bar=0.5,
        note=" (0.5 dB)",
    )
else:
    open_.append("last frame against the last picture not read")
hs = lambda x: max(abs(x["luma_delta"][k]) for k in ("1", "2", "4", "8"))
if all(r[L].get("luma_delta") and r[R].get("luma_delta") for r in rows):
    line(
        7,
        "head shift f1-8",
        [hs(r[L]) for r in rows],
        [hs(r[R]) for r in rows],
        +1,
        2,
        bar=1.0,
        note=" (1.0 grey level)",
    )
else:
    open_.append("head shift not read")

# sound
if all(r[L].get("sound") and r[R].get("sound") for r in rows):
    line(
        8,
        "loudness LUFS",
        [r[L]["sound"]["lufs"] for r in rows],
        [r[R]["sound"]["lufs"] for r in rows],
        0,
        2,
        bar=1.0,
        note=" (1 LU)",
    )
    cl = [(r[L]["sound"]["clip_share"], r[R]["sound"]["clip_share"]) for r in rows]
    q = {s: INF for s, (x, y) in zip(seeds, cl) if y > 0 and x == 0}
    txt = "share %s: %s | %s: %s | peak %s | bar: none new" % (
        L,
        " ".join("%.1e" % x for x, _ in cl),
        R,
        " ".join("%.1e" % y for _, y in cl),
        " ".join("%.3f/%.3f" % (r[L]["sound"]["peak"], r[R]["sound"]["peak"]) for r in rows),
    )
    v = "hold" if not q else "MISS s%s (new clipping; %s)" % (",s".join(q), count(q))
    got[8].append({"name": "clipping", "txt": txt, "q": q, "near": INF if q else 0.0, "v": v})
    print("%-22s %s | %s" % ("clipping", txt, v))
else:
    open_.append("sound not read")

# the pass line, one line a bullet: the row nearest its bar (every missed row after it)
print()
missed = []
for k, title in BULLETS:
    g = got[k]
    if not g:
        print("LINE %d %s: NOT READ" % (k, title))
        continue
    bad = [e for e in g if e["q"]]
    e = max(g, key=lambda e: (bool(e["q"]), e["near"]))
    v = "MISS" if bad else "hold"
    print(
        "LINE %d %s: %s, %d row(s), %d hold | nearest its bar: %s %s | %s"
        % (k, title, v, len(g), len(g) - len(bad), e["name"], e["txt"], e.get("v") or verdict(e["q"]))
    )
    for o in bad:
        missed.append("line %d %s: %s" % (k, o["name"], o.get("v") or verdict(o["q"])))
        if o is not e:
            print("       also missed: %s %s | %s" % (o["name"], o["txt"], o.get("v") or verdict(o["q"])))
print(
    "LINE 9 look: the worker's (worst frame of each pair, lowest frame PSNR: %s; 2x crops of a still background region and of the subject): not judged here"
    % (" ".join("s%s f%s" % (s, r["pair"]["worst_frame"]) for s, r in zip(seeds, rows)))
)
print(
    "LINE 10 first pass, a row (never a drop): PSNR %s | PCC %s | audio cosine %s"
    % (
        " / ".join(f(r["pair"]["psnr_mean"], 2) for r in rows),
        " / ".join(f(r["pair"]["pcc"], 4) for r in rows),
        " / ".join(f(r["pair"].get("audio_cosine"), 2) for r in rows),
    )
)

# the verdict: every line on every seed. Message id 6722's counting is printed beside it and decides nothing.
unread = [k for k, _ in BULLETS if not got[k]]
letter = [m for m in missed if "letter miss" in m]
print()
print(
    "VERDICT %s against %s (mechanical lines 1-8; the look is the worker's and a look miss on any seed is a miss): %s"
    % (
        R,
        L,
        "MISS: %d row(s) over their bars" % len(missed)
        if missed
        else "NOT READ: line(s) %s" % unread
        if unread
        else "HOLD",
    )
)
for m in missed:
    print("  miss: %s" % m)
if missed:
    print(
        "  by message id 6722's counting (reported, lands nothing): %s"
        % ("HOLD with %d letter miss(es)" % len(letter) if len(letter) == len(missed) else "MISSED")
    )
for t in sorted(set(open_)):
    print("  NOT FINAL: %s" % t)

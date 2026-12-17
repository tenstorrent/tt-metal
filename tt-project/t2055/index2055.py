#!/usr/bin/env python3
"""Task 2055: INDEX.txt and the per-seed table of each look-pair folder, from the files the readers wrote.

  index2055.py [--data DIR] [--pairs DIR]

Reads DIR/read/secs-j*.txt (seconds rows), DIR/read/<arm>/judge-<arm>.txt (the rule's lines, device VBench),
DIR/read/<arm>/table-<arm>.md and, when they exist, the CPU rescore logs DIR/score/cpu-<side>-s<seed>.log
(background_consistency and motion_smoothness, the two lines within 0.002 of their bars). Writes
PAIRS/<arm>/INDEX.txt, PAIRS/<arm>/table-<arm>.md and PAIRS/INDEX.txt. Numbers are copied from those files,
none is typed here. Safe to rerun.
"""
import argparse
import json
import shutil
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2055")
ap.add_argument("--pairs", default="/home/smarton/fasth3/private/fast-recipes-table")
a = ap.parse_args()
D, P = Path(a.data), Path(a.pairs)
SEEDS = ("42", "43", "44")
HEAD = "luma lines are read on raw clips; the serving host corrects them for users."
VBHEAD = ("device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every "
          "figure on a page against Console")
CLIP = ("ErosMax (v1t), first + last pictures, 10 s 1344x768, spoken line, seeds 42-44, the same start noise on "
        "both sides; left = the web default 8 small + 3 full LCM as served")
STAMP = "rendered 12-16 PST on blx04 (g15blx04, through its broker), tree ltx-rt 0f426385c2fe, chip clock 1350 MHz"
# arm: (secs file, as served row, arm row, broker job, what it is, how it was switched)
ARMS = {
    "fast31a": ("secs-j1.txt", "srv", "fast31a", 313, "fast 3 + 1 Euler (the Fast checkbox, as served)",
                "MINIMAX_H3_SAMPLER=euler MINIMAX_H3_LOWRES_STEPS=3 MINIMAX_H3_REFINE_STEPS=1 (8 + 3: lcm, 8, 3)"),
    "fast32a": ("secs-j1.txt", "srv", "fast32a", 313, "3 + 2 Euler, as the tree runs it (first pass's sound, no colour step)",
                "MINIMAX_H3_SAMPLER=euler MINIMAX_H3_LOWRES_STEPS=3 MINIMAX_H3_REFINE_STEPS=2"),
    "fast32r": ("secs-j1.txt", "srv", "fast32r", 313, "3 + 2 Euler + colour step + the refine pass's sound",
                "as fast32a, with MINIMAX_H3_REFINE_COLOR=const and the refine pass's sound returned in the driver's "
                "own process: not servable from request keys alone"),
}
UNRUN = {}


def rows(name):
    out = {}
    for l in open(D / "read" / name):
        if l.strip().startswith("{"):
            r = json.loads(l)
            out[r["arm"]] = r
    return out


def f3(x):
    return "none" if x is None else "%.3f" % x


def secline(r):
    s = r["sections_s"]
    return ("%s (n=%d): %s s a clip (sd %s) | encoder %s, picture encode %s, denoising %s, audio %s, decode %s "
            "(sum %s) | small forward %s, full forward %s, first full %s | 1-minute load %s | chip clock %s MHz | "
            "trace misses %d" % (r["arm"], r["n"], f3(r["wall_s"]), f3(r["wall_sd"]), f3(s["encoder"]), f3(s["vae_encode"]),
                                 f3(s["denoising"]), f3(s["audio"]), f3(s["vae"]), f3(r["sections_sum"]),
                                 f3(r["small_steady_s"]), f3(r["full_steady_s"]), f3(r["full_first_s"]),
                                 "-".join(str(x) for x in (min(r["load1"]), max(r["load1"]))),
                                 "/".join(str(x) for x in sorted({c for p in r["aiclk"] for c in p})), sum(r["misses"])))


def cpu(side):
    out = {}
    for s in SEEDS:
        p = D / "score" / ("cpu-%s-s%s.log" % (side, s))
        if p.exists():
            for l in open(p, errors="replace"):
                if "VB {" in l:
                    out[s] = json.loads(l[l.index("VB {") + 3:])
    return out


def cpulines(arm):
    L, R = cpu("srv"), cpu(arm)
    if len(L) < 3 or len(R) < 3:
        return ["CPU rescore of the two lines within 0.002 of their bars: not in yet (as served %d, %s %d of 3 clips)."
                % (len(L), arm, len(R))], None
    out, verdicts = [], {}
    for dim in ("background_consistency", "motion_smoothness"):
        x, y = [L[s][dim] for s in SEEDS], [R[s][dim] for s in SEEDS]
        bar = st.mean(x) - st.stdev(x)
        v = "pass" if st.mean(y) >= bar - 1e-12 else "MISS"
        verdicts[dim] = (v, st.mean(y), bar)
        out.append("CPU %-23s as served %s mean %.4f sd %.4f | %s %s mean %.4f | bar %.4f | %s" % (
            dim, " ".join("%.4f" % q for q in x), st.mean(x), st.stdev(x), arm, " ".join("%.4f" % q for q in y), st.mean(y), bar, v))
    return out, verdicts


top = ["Look pairs of task 2055: the ErosMax fast recipes against 8 + 3. " + CLIP + ".", STAMP + ".", HEAD, VBHEAD,
       "Seconds are blx04's, single clip, all arms in one job; the 10-at-once seconds are in TABLE.md.",
       "Each folder: <arm>-s<seed>.mp4 (as served left, the arm right, the difference video directly below each colour "
       "video), stills at frames 8, 24, 120, last and the worst frame, 2x crops of a still background region and of the "
       "subject, bg/ (the still-background mask and its map), table-<arm>.md (per seed) and INDEX.txt.",
       "Nothing here is landed or set on serving: rows and pairs for the owner's agent's look.", ""]
for arm, (sf, lk, rk, job, what, how) in ARMS.items():
    r = rows(sf)
    L, R = r[lk], r[rk]
    judge = open(D / "read" / arm / ("judge-%s.txt" % arm)).read().rstrip("\n")
    cl, cv = cpulines(arm)
    saved = L["wall_s"] - R["wall_s"]
    out = ["%s: %s" % (arm, what), CLIP, "left = as served, right = %s" % arm, "switch: " + how,
           "forwards: as served = %s; %s = %s" % (L["forwards"], arm, R["forwards"]),
           STAMP + ", broker job %d" % job, HEAD, VBHEAD, "",
           "SECONDS (blx04, single clip, both sides in one job; 10 at once: TABLE.md)",
           secline(L), secline(R), "saved: %.2f s a clip" % saved, "",
           "LINES (PASS-LINES.md was committed 12-16 22:11 PST, before any clip was rendered; right minus left against the spread of "
           "as served over its seeds; values per seed 42 43 44)", judge, ""] + cl + ["",
           "FILES", "%s-s<seed>.mp4: as served | %s, the difference video directly below each colour video" % (arm, arm),
           "%s-s<seed>-f8/f24/f120/flast/fworst.png: stills, left | right" % arm,
           "%s-s<seed>-crop2x-f<frame>-bg.png / -subject.png: 2x crops, start picture | as served | %s" % (arm, arm),
           "bg/%s-s<seed>.mask.jpg, .swim.jpg: the still-background mask and its map, as served | %s" % (arm, arm),
           "table-%s.md: the per-seed table" % arm, ""]
    (P / ("t2055-" + arm)).mkdir(parents=True, exist_ok=True)
    (P / ("t2055-" + arm) / "INDEX.txt").write_text("\n".join(out))
    shutil.copyfile(D / "read" / arm / ("table-%s.md" % arm), P / ("t2055-" + arm) / ("table-%s.md" % arm))
    bg = [l for l in judge.splitlines() if l.startswith("background ratio")]
    fq = [l for l in judge.splitlines() if l.startswith("flick1923")]
    ms = [l for l in judge.splitlines() if l.startswith("MISSES")]
    top += ["t2055-%s/  %s | %s" % (arm, what, R["forwards"]),
            "  seconds: as served %.3f, %s %.3f, saved %.2f s a clip" % (L["wall_s"], arm, R["wall_s"], saved)] + \
           ["  " + l for l in bg + fq + ms] + ["  " + l for l in cl] + [""]
top += ["TABLE.md: the speed-against-quality table of the three recipes.", ""]
(P / "INDEX.txt").write_text("\n".join(top))
print("wrote", P / "INDEX.txt", "and", ", ".join(ARMS))

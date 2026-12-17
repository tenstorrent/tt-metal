#!/usr/bin/env python3
"""Task 1998: INDEX.txt and the per-seed table of each look-pair folder, from the files the readers wrote.

  index1998.py [--data DIR] [--pairs DIR]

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
ap.add_argument("--data", default="/home/smarton/fasth3/data/t1998")
ap.add_argument("--pairs", default="/home/smarton/fasth3/private/web-default-beyond-list")
a = ap.parse_args()
D, P = Path(a.data), Path(a.pairs)
SEEDS = ("42", "43", "44")
HEAD = "luma lines are read on raw clips; the serving host corrects them for users."
VBHEAD = ("device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every "
          "figure on a page against Console")
CLIP = ("ErosMax web default, first + last pictures, 10 s 1344x768, two-pass 8 small + 3 full LCM, device LCM step "
        "on, seeds 42-44, the same start noise on both sides")
STAMP = "rendered 12-16 PST on yyz2-c21u08 (the ErosMax lane, through the box's broker), tree ltx-rt 4f60c90b109a"
# arm: (secs file, as served row, arm row, broker job, what it is, how it was switched)
ARMS = {
    "sol3": ("secs-j4-joined.txt", "srv+srv2", "sol3+sol3r", 336, "Sol sparse attention on the 3 full forwards",
             "H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0, preset tau 1.13 (the card's 13% SLA), reached through a patch of "
             "the driver's own process: the tree has no switch that puts Sol on the full forwards"),
    "qkv": ("secs-j2.txt", "srv", "qkv", 338, "to_qkv matmul at lofi", "MINIMAX_H3_QKV_MM_FIDELITY=lofi at load (served: hifi2)"),
    "sol3qkv": ("secs-j2.txt", "srv", "sol3qkv", 338, "Sol on the 3 full forwards + to_qkv lofi",
                "both of the above; Sol through the same process patch"),
    "small05": ("secs-j3.txt", "srv", "small05", 342, "half-size first pass (672x384), a stand-in for the card's 0.3 MP first pass",
                "MINIMAX_H3_LOWRES_SCALE=1/2 (served: 2/3); the card's 736x416 at 1.83x cannot be set: one fraction serves both axes"),
}
UNRUN = {
    "bf8": "bf8 linears: no switch in the tree (only the constructor argument ff1_output_dtype). Needs an env switch, "
           "a dtype per Linear with its fidelity entry and a bf8 weight cache of the served file, then a same-noise job.",
    "small03": "the card's first pass (0.3 MP, 736x416, 1.83x): MINIMAX_H3_LOWRES_SCALE is one fraction for both axes "
               "(46/84 is not 26/48). Needs a low-res size per axis with the pictures' low-res rows and a denoise "
               "shape of its own; the learned upscaler takes any low size. small05 is the stand-in that could run.",
}


def rows(name):
    out = {}
    for l in open(D / "read" / name):
        if l.strip().startswith("{"):
            r = json.loads(l)
            out[r["arm"]] = r
    return out


def secline(r):
    s = r["sections_s"]
    return ("%s (n=%d): %.3f s a clip (sd %.3f) | encoder %.3f, picture encode %.3f, denoising %.3f, audio %.3f, decode %.3f "
            "(sum %.3f) | small forward %.3f, full forward %.3f, first full %.3f | 1-minute load %s | chip clock %s MHz | "
            "trace misses %d" % (r["arm"], r["n"], r["wall_s"], r["wall_sd"], s["encoder"], s["vae_encode"], s["denoising"],
                                 s["audio"], s["vae"], r["sections_sum"], r["small_steady_s"], r["full_steady_s"],
                                 r["full_first_s"], "-".join(str(x) for x in (min(r["load1"]), max(r["load1"]))),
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


top = ["Look pairs of task 1998: the beyond-list switches on the " + CLIP + ".", STAMP + ".", HEAD, VBHEAD,
       "Seconds are the lane's (yyz2-c21u08): never set beside a blx04 row.",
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
           "SECONDS (lane yyz2-c21u08, both sides in one job; never set beside a blx04 row)",
           secline(L), secline(R), "saved: %.2f s a clip" % saved, "",
           "LINES (the rule was written 12-16 11:52 PST, before any clip was opened; right minus left against the spread of "
           "as served over its seeds; values per seed 42 43 44)", judge, ""] + cl + ["",
           "FILES", "%s-s<seed>.mp4: as served | %s, the difference video directly below each colour video" % (arm, arm),
           "%s-s<seed>-f8/f24/f120/flast/fworst.png: stills, left | right" % arm,
           "%s-s<seed>-crop2x-f<frame>-bg.png / -subject.png: 2x crops, start picture | as served | %s" % (arm, arm),
           "bg/%s-s<seed>.mask.jpg, .swim.jpg: the still-background mask and its map, as served | %s" % (arm, arm),
           "table-%s.md: the per-seed table" % arm, ""]
    (P / arm).mkdir(parents=True, exist_ok=True)
    (P / arm / "INDEX.txt").write_text("\n".join(out))
    shutil.copyfile(D / "read" / arm / ("table-%s.md" % arm), P / arm / ("table-%s.md" % arm))
    bg = [l for l in judge.splitlines() if l.startswith("background ratio")]
    fq = [l for l in judge.splitlines() if l.startswith("flick1923")]
    ms = [l for l in judge.splitlines() if l.startswith("MISSES")]
    top += ["%s/  %s | %s" % (arm, what, R["forwards"]),
            "  seconds: as served %.3f, %s %.3f, saved %.2f s a clip" % (L["wall_s"], arm, R["wall_s"], saved)] + \
           ["  " + l for l in bg + fq + ms] + ["  " + l for l in cl] + [""]
top += ["Cells that could not run:"] + ["  %s: %s" % kv for kv in UNRUN.items()] + [""]
(P / "INDEX.txt").write_text("\n".join(top))
print("wrote", P / "INDEX.txt", "and", ", ".join(ARMS))

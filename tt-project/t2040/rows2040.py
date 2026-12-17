#!/usr/bin/env python3
"""Task 2040: the ROWS text of the beyond-list arms, from the files the readers wrote.

  rows2040.py [--data DIR] [--out FILE]

Reads DIR/read/secs-j*.txt, DIR/read/<arm>/judge-<arm>.txt and, when they exist, the CPU rescore logs
DIR/score/cpu-<side>-s<seed>.log. Writes FILE (default DIR/read/ROWS-beyond-list.md) and prints one short line per
arm. Numbers are copied or computed from those files, none is typed here. Safe to rerun.
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2040")
ap.add_argument("--out", default="")
a = ap.parse_args()
D = Path(a.data)
OUT = Path(a.out) if a.out else D / "read" / "ROWS-beyond-list.md"
SEEDS = ("42", "43", "44")
ARMS = {
    "sol3": ("secs-j4-joined.txt", "srv+srv2", "sol3+sol3r", 336, "Sol sparse attention on the 3 full forwards (tau 1.13, "
             "the card's 13% SLA; by a patch of the driver's own process: the tree has no switch for it)"),
    "qkv": ("secs-j2.txt", "srv", "qkv", 338, "to_qkv matmul at lofi (MINIMAX_H3_QKV_MM_FIDELITY=lofi at load; served hifi2)"),
    "sol3qkv": ("secs-j2.txt", "srv", "sol3qkv", 338, "Sol on the 3 full forwards + to_qkv lofi"),
    "small05": ("secs-j3.txt", "srv", "small05", 342, "half-size first pass 672x384 (MINIMAX_H3_LOWRES_SCALE=1/2; served 2/3), "
                "the stand-in for the card's 0.3 MP first pass, which cannot be set"),
}
LINE = re.compile(r"^(.*?)\s+srv: (.*?) \| (\w+): (.*?) \| diff (.*?) \| bar ([\d.]+).*\| (pass|MISS.*)$")


def rows(name):
    out = {}
    for l in open(D / "read" / name):
        if l.strip().startswith("{"):
            r = json.loads(l)
            out[r["arm"]] = r
    return out


def split(r):
    s = r["steps_s"]
    return sum(s[:8]), sum(s[8:])


def sec(r):
    s = r["sections_s"]
    sm, fu = split(r)
    return ("%.3f s (sd %.3f, n=%d) = encoder %.3f + picture encode %.3f + denoising %.3f + audio %.3f + decode %.3f "
            "+ residue %.3f | denoising = 8 small %.3f + 3 full %.3f (%s) + residue %.3f | steady small %.3f, full %.3f | "
            "1-minute load %.1f-%.1f, chip clock %s MHz, trace misses %d"
            % (r["wall_s"], r["wall_sd"], r["n"], s["encoder"], s["vae_encode"], s["denoising"], s["audio"], s["vae"],
               r["wall_s"] - r["sections_sum"], sm, fu, " ".join("%.3f" % x for x in r["steps_s"][8:]),
               s["denoising"] - sm - fu, r["small_steady_s"], r["full_steady_s"], min(r["load1"]), max(r["load1"]),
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
        return ["CPU rescore of the two VBench lines within 0.002 of their bars: not in yet (as served %d, %s %d of 3 "
                "clips)" % (len(L), arm, len(R))], ""
    out, short = [], []
    for dim in ("background_consistency", "motion_smoothness"):
        x, y = [L[s][dim] for s in SEEDS], [R[s][dim] for s in SEEDS]
        bar = st.mean(x) - st.stdev(x)
        v = "pass" if st.mean(y) >= bar - 1e-12 else "MISS"
        out.append("CPU %s: as served %s (mean %.4f, sd %.4f) | %s %s (mean %.4f) | bar %.4f | %s" % (
            dim, " ".join("%.4f" % q for q in x), st.mean(x), st.stdev(x), arm, " ".join("%.4f" % q for q in y),
            st.mean(y), bar, v))
        short.append("%s %.4f against bar %.4f %s" % (dim.split("_")[0], st.mean(y), bar, v))
    return out, "CPU " + ", ".join(short)


text = ["ROWS beyond-list arms (task 2040)", "",
        "luma lines are read on raw clips; the serving host corrects them for users", "",
        "Clip: ErosMax web default, first + last pictures, 10 s 1344x768, two-pass 8 small + 3 full LCM, device LCM step on, "
        "seeds 42-44, the same start noise on both sides, both sides in one job.",
        "Rendered 12-16 PST on yyz2-c21u08 (the ErosMax lane, through the box's broker), tree ltx-rt 4f60c90b109a. The "
        "seconds are that lane's: never set beside a blx04 row.",
        "VBench: device backend (wide sweeps and first reads); the two lines within 0.002 of their bars are rescored on CPU.",
        "Rule (written 12-16 11:52 PST, before any clip was opened): arm minus as served against the spread of as served "
        "over its seeds; background ratio outside 0.613-1.250 on any seed = the background swims.",
        "Nothing here lands or is set on serving.", ""]
short = []
for arm, (sf, lk, rk, job, what) in ARMS.items():
    r = rows(sf)
    L, R = r[lk], r[rk]
    saved = L["wall_s"] - R["wall_s"]
    (ls, lf), (rs, rf) = split(L), split(R)
    judge = [l.rstrip("\n") for l in open(D / "read" / arm / ("judge-%s.txt" % arm))]
    bg = next(l for l in judge if l.startswith("background ratio"))
    ratios = [float(x) for x in bg.split(":")[1].split("|")[0].split()]
    swim = [float(x) for x in bg.split("srv swim")[1].split("(")[0].split()]
    armswim = [q * w for q, w in zip(ratios, swim)]
    bgv = bg.rsplit("|", 1)[1].strip()
    fq = next(l for l in judge if l.startswith("flick1923"))
    m = LINE.match(fq)
    fqs, fqa, fqd, fqbar, fqv = m.group(2), m.group(4), m.group(5), float(m.group(6)), m.group(7)
    misses = []
    for l in judge:
        m = LINE.match(l)
        if m and m.group(7).startswith("MISS"):
            d, bar = m.group(5).split(), float(m.group(6))
            idx = [SEEDS.index(s.strip().lstrip("s")) for s in m.group(7).replace("MISS", "").split(",")]
            misses.append("%s: %s against bar %s (%s)" % (
                m.group(1).strip(), ", ".join("s%s %s" % (SEEDS[i], d[i]) for i in idx), m.group(6),
                ", ".join("%.1fx" % (abs(float(d[i])) / bar) for i in idx)))
        elif l.startswith("VB ") and "MISS" in l:
            misses.append(re.sub(r"\s+", " ", l.split("[device]")[0]).strip() + " [device]")
        elif l.startswith("background ratio") and "MISS" in l:
            misses.append("background ratio: %s against the limit 1.250" % ", ".join(
                "s%s %.3f" % (s, q) for s, q in zip(SEEDS, ratios) if not 0.613 <= q <= 1.250))
    cl, cs = cpulines(arm)
    fp = next(l for l in judge if l.startswith("first pass"))
    vb = [re.sub(r"\s+", " ", l).strip() for l in judge if l.startswith("VB ")]
    text += ["## %s: %s" % (arm, what), "forwards: %s (as served: %s); broker job %d" % (R["forwards"], L["forwards"], job),
             "seconds: as served %.3f -> %s %.3f, saved %.2f s a clip (8 small forwards %.3f, 3 full forwards %.3f, other "
             "sections %.3f) | still background, grey levels a frame, seeds 42 43 44: as served %s, %s %s, ratio %s (%s) | "
             "still-quarter flicker: as served %s, %s %s, diff %s against bar %s (%s)"
             % (L["wall_s"], arm, R["wall_s"], saved, ls - rs, lf - rf, saved - (ls - rs) - (lf - rf),
                " ".join("%.3f" % x for x in swim), arm, " ".join("%.3f" % x for x in armswim),
                " ".join("%.3f" % x for x in ratios), bgv, fqs, arm, fqa, fqd, "%g" % fqbar, fqv),
             "as served: " + sec(L), "%s: %s" % (arm, sec(R)),
             "misses (%d lines; value per missed seed, bar, miss over bar):" % len(misses)] + ["  " + x for x in misses] + \
            vb + cl + [fp, ""]
    short.append("%s saves %.2f s (%.2f -> %.2f) | still background %s -> %s, ratio %s (%s) | still-quarter flicker diff %s "
                 "(bar %g, %s) | %d lines miss%s" % (
                     arm, saved, L["wall_s"], R["wall_s"], " ".join("%.3f" % x for x in swim),
                     " ".join("%.3f" % x for x in armswim), " ".join("%.2f" % x for x in ratios), bgv, fqd, fqbar, fqv,
                     len(misses), (" | " + cs) if cs else ""))
text += ["## Cells that could not run",
         "bf8 linears: no switch in the tree (only the constructor argument ff1_output_dtype). Needs an env switch, a dtype "
         "per Linear with its fidelity entry and a bf8 weight cache of the served file, then a same-noise job.",
         "small03, the card's first pass (0.3 MP, 736x416, 1.83x): MINIMAX_H3_LOWRES_SCALE is one fraction for both axes "
         "(46/84 is not 26/48). Needs a low-res size per axis with the pictures' low-res rows and a denoise shape of its "
         "own; the learned upscaler takes any low size.", ""]
OUT.write_text("\n".join(text))
print("wrote", OUT)
print("\n".join(short))

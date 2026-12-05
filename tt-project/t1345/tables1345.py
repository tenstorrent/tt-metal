#!/usr/bin/env python3
"""tables1345.py DIR: the tables of task 1345 from the row files measure1345.py wrote in DIR.

Reads rows-fur.txt, rows-fur-web-pass.txt, rows-whole.txt, rows-whole-web-pass.txt, rows-fur-sharp.txt,
rows-whole-sharp.txt and flick-0-24.jsonl; prints per seed and mean rows, the cause-8 cells and the fade tests."""
import json
import os
import re
import sys

D = sys.argv[1]
SEEDS = ("42", "43", "44")
ENC = "libx264 veryfast crf 17, bframes=0, mbtree=0"
EXPORT = {"raw": f"{ENC}, no sharpen, lossless frames as they are",
          "as8": f"{ENC}, no sharpen, tone lift, pin, 8-frame fade (as served)",
          "as12": f"{ENC}, no sharpen, tone lift, pin, 12-frame fade",
          "as16": f"{ENC}, no sharpen, tone lift, pin, 16-frame fade",
          "raw-sharp": f"{ENC}, unsharp=5:5:0.5:5:5:0, lossless frames as they are",
          "as8-sharp": f"{ENC}, unsharp=5:5:0.5:5:5:0, tone lift, pin, 8-frame fade",
          "web": "serving's own clip (em4, /home/smarton/chat-run/cb/b1/em4-s4x.mp4), read without the repeated frame"}


def rows(name):
    """{(arm, seed): {"frames": [...], "detail": [...], "luma": [...]}}"""
    out, key = {}, None
    for line in open(os.path.join(D, name)):
        m = re.match(r"(\S+\.mp4) frames", line)
        if m:
            c = m.group(1)
            w = re.match(r"em4-s(\d+)\.mp4", c)
            v = re.match(r"v1t-ex4fl-10-2p4-s(\d+)-(.+)\.mp4", c)
            key = ("web", w.group(1)) if w else (v.group(2), v.group(1))
            out[key] = {}
            continue
        m = re.match(r"\s+(frame|detail|luma)\s*:(.*)", line)
        if m and key:
            out[key][m.group(1) if m.group(1) != "frame" else "frames"] = [float(x) for x in m.group(2).split()]
    return out


def table(title, r, arms, field="detail", fmt="%6.2f"):
    print(title)
    fr = next(iter(r.values()))["frames"]
    print("  %-14s" % "frame" + "".join("%6d" % f for f in fr))
    for arm in arms:
        got = [r[(arm, s)][field] for s in SEEDS if (arm, s) in r]
        if not got:
            continue
        for s in SEEDS:
            if (arm, s) in r:
                print("  %-14s" % f"{arm} s{s}" + "".join(fmt % x for x in r[(arm, s)][field]))
        print("  %-14s" % f"{arm} mean" + "".join(fmt % (sum(c) / len(c)) for c in zip(*got)))
    print()


fur, whole = rows("rows-fur.txt"), rows("rows-whole.txt")
fur.update(rows("rows-fur-web-pass.txt"))
whole.update(rows("rows-whole-web-pass.txt"))
furs, wholes = rows("rows-fur-sharp.txt"), rows("rows-whole-sharp.txt")

print("Tables of FastH3 task 1345: serving's pin and fade on task 1315's lossless 2p4 frames (ErosMax, first+last")
print("picture, seeds 42-44, 10 s 1344x768). Detail = variance of the Laplacian of stored Y as a share of the start")
print("picture's same window. Exports:")
for k, v in EXPORT.items():
    print(f"  {k:10s} {v}")
print()
A = ("raw", "as8", "as12", "as16", "web")
table("1. Fur window (BOX=100,330,320,240, MARGIN=16), detail", fur, A)
print("  TT Console LightX2V, same window: 2.39 / 2.45 / 2.31 at frames 8 / 24 / 120 (its own export).")
print("  Blur line (LINE-0625, raw export): 2.09 / 2.15 / 2.01 at frames 8 / 24 / 120.\n")
table("2. Whole frame (MARGIN=16, no BOX), detail: the second view", whole, A)
table("3. Fur window, luma against the picture on the still pixels (grey levels; the still mask is each clip's own)",
      fur, A, "luma", "%+6.1f")
table("4. Sharpened exports, fur window, detail", furs, ("raw-sharp", "as8-sharp"))
table("5. Sharpened exports, whole frame, detail", wholes, ("raw-sharp", "as8-sharp"))

print("6. Cause: |as8 - web| in the fur window at frames 1-5 (reading: every cell within 0.15)")
worst = 0.0
for s in SEEDS:
    d = [abs(round(fur[("as8", s)]["detail"][f], 2) - round(fur[("web", s)]["detail"][f], 2)) for f in range(1, 6)]
    worst = max(worst, *d)
    print(f"  s{s}  " + "  ".join("%.2f" % x for x in d) + "    raw there: " +
          " ".join("%.2f" % fur[("raw", s)]["detail"][f] for f in range(1, 6)))
print("  worst cell %.2f: %s\n" % (worst, "cause confirmed" if worst <= 0.15 + 1e-9 else "not confirmed"))

print("7. Longer fade, test 1: frames 6-10 at or over the same export's frame 12 less 0.15 (fur window)")
for arm in ("as16", "as12", "as8", "raw"):
    for s in SEEDS:
        dt = fur[(arm, s)]["detail"]
        line = round(dt[12], 2) - 0.15
        cells = [round(dt[f], 2) for f in range(6, 11)]
        miss = [f for f, c in zip(range(6, 11), cells) if c < line - 1e-9]
        print(f"  {arm:5s} s{s}  line {line:.2f}  frames 6-10 " + " ".join("%.2f" % c for c in cells) +
              ("   pass" if not miss else "   misses at frames " + ",".join(map(str, miss))))
print("  (as8 and raw are given as information: the test is the longer fade's.)\n")

print("8. Flicker over frames 0-24, still pixels of the whole frame (mask from the raw export of the seed), mean |Y[n+1]-Y[n]|")
fl = {}
for line in open(os.path.join(D, "flick-0-24.jsonl")):
    j = json.loads(line)
    v = re.match(r"v1t-ex4fl-10-2p4-s(\d+)-(.+)\.mp4", j["clip"])
    fl[(v.group(2), v.group(1))] = j
for k, label in (("flicker_0_24", "frames 0-24"), ("flicker_0_8", "frames 0-8"), ("flicker_8_16", "frames 8-16"),
                 ("flicker_16_24", "frames 16-24"), ("text_0_24", "text window 0-24"), ("leaves_0_24", "leaves window 0-24")):
    print(f"  {label}")
    for arm in ("raw", "as8", "as12", "as16"):
        v = [fl[(arm, s)][k] for s in SEEDS]
        r8 = [fl[(arm, s)][k] / fl[("as8", s)][k] for s in SEEDS]
        print(f"    {arm:5s} " + " ".join("%.4f" % x for x in v) + "  mean %.4f" % (sum(v) / 3) +
              "   against as8: " + " ".join("%.3f" % x for x in r8))
print("  Reading: as16's frames 0-24 figure under 1.03 times as8's on each seed.")

# Task 1923: the wall-shimmer form (measure1923.shimmer_map, frames 215..242) read in the knit box and in the mouth
# box (mouth near closed there), for every clip and sharpen; and the mean luma of frames 0, 8, 24, 120 of the clips
# with no sharpen. Rows to <clips>/regions.jsonl. Project host, CPU, under fasth3-cpu.
#   region1923.py <clips folder>
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure1923 as m

D = sys.argv[1]
KNIT = (416, 548, 160, 112)
MOUTH = (608, 280, 160, 80)
out = os.path.join(D, "regions.jsonl")
done = {json.loads(l)["clip"] for l in open(out)} if os.path.exists(out) else set()
for p in sorted(glob.glob(os.path.join(D, "*-s4?-u??.mp4"))):
    clip = os.path.basename(p)[:-4]
    if clip in done:
        continue
    mp, _, n = m.shimmer_map(p)
    row = {"clip": clip, "frames": n, "S_knit": round(float(m.patch_mean(mp, KNIT)), 4), "S_mouth": round(float(m.patch_mean(mp, MOUTH)), 4),
           "S_wall": round(float(m.patch_mean(mp)), 4)}
    if clip.endswith("u00"):
        g = m.read_gray(p, size=(672, 384), first=0, last=120)
        row["luma"] = {str(f): round(float(g[f].mean()), 2) for f in (0, 8, 24, 120)}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
print("T1923 REGIONS done")

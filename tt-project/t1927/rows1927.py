# Task 1927 rows (project host, CPU, under fasth3-cpu): task 1923's measures, unchanged, on each first-generation
# export <arm>-s<seed>-<variant>.mp4 (variants u00 none, u25 unsharp 0.25, k25 / k15 / k10 the rounding kernel):
#   S wall / knit / mouth  measure1923.shimmer_map (frames 215..242), mean in task 1923's boxes
#   F    measure1923.flick still_quarter;  F23  the same on a crf 23 re-encode (rows1923.py's command)
#   luma of frames 0 / 8 / 24 / 120 for the u00 clips (region1923.py's form)
# One row a clip, appended to <clips>/measures.jsonl; a clip that has its row is skipped.
#   rows1927.py <clips folder>
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1923"))
import measure1923 as m

KNIT = (416, 548, 160, 112)
MOUTH = (608, 280, 160, 80)
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"

d = sys.argv[1]
out = os.path.join(d, "measures.jsonl")
have = {json.loads(l)["clip"] for l in open(out)} if os.path.exists(out) else set()
os.makedirs(os.path.join(d, "enc23"), exist_ok=True)
for p in sorted(glob.glob(os.path.join(d, "*-s4?-???.mp4"))):
    clip = os.path.basename(p)[:-4]
    if clip in have:
        continue
    arm, seed, variant = clip.split("-")
    mp, _, n = m.shimmer_map(p)
    fl = m.flick(p)
    p23 = os.path.join(d, "enc23", clip + ".mp4")
    if not os.path.exists(p23):
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", p, "-c:v", "libx264", "-preset", "veryfast"]
        cmd += ["-crf", "23", "-pix_fmt", "yuv420p", "-x264-params", X264, "-threads", "4", "-r", "24", "-an"]
        subprocess.run(cmd + [p23[:-4] + ".tmp.mp4"], check=True)
        os.replace(p23[:-4] + ".tmp.mp4", p23)
    row = {
        "clip": clip,
        "arm": arm,
        "seed": int(seed[1:]),
        "variant": variant,
        "S": round(m.patch_mean(mp, m.PATCH), 4),
        "S_knit": round(m.patch_mean(mp, KNIT), 4),
        "S_mouth": round(m.patch_mean(mp, MOUTH), 4),
        "F": round(fl["still_quarter"], 4),
        "F23": round(m.flick(p23)["still_quarter"], 4),
        "frames": fl["frames"] + 24,
        "s_frames": n,
        "bytes": os.path.getsize(p),
    }
    if variant == "u00":
        g = m.read_gray(p, size=(672, 384), first=0, last=120)
        row["luma"] = {str(i): round(float(g[i].mean()), 2) for i in (0, 8, 24, 120)}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("T1927 ROW " + json.dumps(row), flush=True)
print("T1927 ROWS", sum(1 for _ in open(out)))

# Task 1936 rows (project host, CPU, under fasth3-cpu). Task 1923's measures, unchanged (measure1923.py), with the
# windows of rows1927.py, as RULE.txt fixes them:
#   S wall / knit / mouth   shimmer_map over frames 215..242, mean in the wall patch, the sweater (knit) window and the
#                           mouth window; read on the raw frames (before any export), on u00 (hqdn3d only) and on k25
#                           (the export as served today)
#   F   flick still_quarter on the crf 17 export;   F23 the same on a crf 23 re-encode of k25
#   teeth   mouth-box shimmer over frames 24..238 on all crop pixels and on teeth pixels (min(r, g, b) > 185) of the
#           k25 clip (teeth1927.py's form), and the teeth pixels at the seed's pick frame
#   luma    mean grey of the raw frames 0 / 8 / 24 / 120 (luma lines are read on raw clips)
# One row a clip, appended to <clips>/measures.jsonl; a clip that has its row is skipped.
#   rows1936.py <clips folder> <name>=<frames.npy>...      my clips: needs <name>-u00.mp4 and <name>-k25.mp4
#   rows1936.py <clips folder> --ref <name>=<exported.mp4>...   a clip of another export (read only): S, F, F23, teeth
import json
import os
import subprocess
import sys

import numpy as np
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1923"))
import measure1923 as m

KNIT = (416, 548, 160, 112)
MOUTH = (608, 280, 160, 80)
RAW = (1344, 768)
PICK = {42: 165, 43: 46, 44: 42}
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"


def three(mp):
    return [round(m.patch_mean(mp, w), 4) for w in (m.PATCH, KNIT, MOUTH)]


def enc23(p, out):
    if not os.path.exists(out):
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", p, "-c:v", "libx264", "-preset", "veryfast"]
        cmd += ["-crf", "23", "-pix_fmt", "yuv420p", "-x264-params", X264, "-threads", "4", "-r", "24", "-an"]
        subprocess.run(cmd + [out[:-4] + ".tmp.mp4"], check=True)
        os.replace(out[:-4] + ".tmp.mp4", out)
    return out


def teeth(path, seed):
    x, y, w, h = MOUTH
    cmd = m.FF + ["-i", path, "-vf", f"crop={w}:{h}:{x}:{y}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    rgb = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, h, w, 3)
    mask = rgb.min(axis=-1) > 185
    g = rgb[24:239].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    hp = g - uniform_filter(g, size=(1, 5, 5), mode="reflect")
    d2 = np.abs((hp[:-2] + hp[2:]) / 2 - hp[1:-1])
    k = mask[24:239][1:-1]
    return {
        "all": round(float(d2.mean()), 4),
        "teeth": round(float(d2[k].mean()), 4) if k.any() else None,
        "pick": PICK.get(seed),
        "teeth_px": int(mask[PICK[seed]].sum()) if seed in PICK else None,
    }


def exported(row, p, d, clip, seed):
    mp, _, n = m.shimmer_map(p)
    fl = m.flick(p)
    row["S"], row["S_knit"], row["S_mouth"] = three(mp)
    row["F"] = round(fl["still_quarter"], 4)
    row["F23"] = round(m.flick(enc23(p, os.path.join(d, "enc23", clip + ".mp4")))["still_quarter"], 4)
    row["frames"], row["s_frames"] = fl["frames"] + 24, n
    row["teeth"] = teeth(p, seed)


d = sys.argv[1]
ref = len(sys.argv) > 2 and sys.argv[2] == "--ref"
out = os.path.join(d, "measures.jsonl")
have = {json.loads(l)["clip"] for l in open(out)} if os.path.exists(out) else set()
os.makedirs(os.path.join(d, "enc23"), exist_ok=True)
for a in sys.argv[3 if ref else 2:]:
    name, src = a.split("=", 1)
    if name in have:
        continue
    arm, seed = name.rsplit("-s", 1)
    row = {"clip": name, "arm": arm, "seed": int(seed)}
    if ref:
        row["ref"] = src
        exported(row, src, d, name, int(seed))
    else:
        u00, k25 = (os.path.join(d, f"{name}-{v}.mp4") for v in ("u00", "k25"))
        exported(row, k25, d, name + "-k25", int(seed))
        row["raw"] = three(m.shimmer_map(src, raw=RAW)[0])
        row["u00"] = three(m.shimmer_map(u00)[0]) + [round(m.flick(u00)["still_quarter"], 4)]
        g = m.read_gray(src, first=0, last=120, raw=RAW)
        row["luma"] = {str(i): round(float(g[i].mean()), 2) for i in (0, 8, 24, 120)}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("T1936 ROW " + json.dumps(row), flush=True)
print("T1936 ROWS", sum(1 for _ in open(out)) if os.path.exists(out) else 0)

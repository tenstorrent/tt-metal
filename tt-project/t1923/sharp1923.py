# Task 1923: why export sharpen 0.10 reads like 0.25 in still areas. Second generation, on the project host (CPU,
# under fasth3-cpu): the exported raw clip <arm>-s<seed>-u00.mp4 is decoded and exported again with (g2-00) no filter,
# (g2-u25, g2-u10) ffmpeg's unsharp on 8-bit frames as the export chain does, (g2-h25) the same unsharp on 10-bit
# frames (format=yuv420p10le before it, yuv420p after), (g2-x25) on 16-bit frames. Per variant S and F as RULE.txt names them, and on frame 230
# the share of wall-patch pixels the filter moved by -1 / 0 / +1 and the patch's mean shift (lossless Y plane).
#   sharp1923.py <clips folder> <out folder> <clip stem>...        e.g. a-s42 a-s44
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure1923 import PATCH, flick, patch_mean, shimmer_map

D, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
V = {
    "g2-00": None,
    "g2-u25": "unsharp=5:5:0.25:5:5:0",
    "g2-u10": "unsharp=5:5:0.10:5:5:0",
    "g2-h25": "format=yuv420p10le,unsharp=5:5:0.25:5:5:0,format=yuv420p",
    "g2-x25": "format=yuv420p16le,unsharp=5:5:0.25:5:5:0,format=yuv420p",
    # the same 0.25 unsharp as one 5x5 kernel (1280 at the centre minus the binomial blur, over 1024) through ffmpeg's
    # convolution filter, which rounds to nearest where unsharp floors
    "g2-c25": "convolution=0m='-1 -4 -6 -4 -1 -4 -16 -24 -16 -4 -6 -24 1244 -24 -6 -4 -16 -24 -16 -4 -1 -4 -6 -4 -1':0rdiv=0.0009765625",
    "g2-c10": "convolution=0m='-1 -4 -6 -4 -1 -4 -16 -24 -16 -4 -6 -24 2780 -24 -6 -4 -16 -24 -16 -4 -1 -4 -6 -4 -1':0rdiv=0.000390625",
}
FF = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "4"]
W, H = 1344, 768


def yplane(src, vf):
    f = "select=eq(n\\,230)," + (vf + "," if vf else "") + "extractplanes=y"
    raw = subprocess.run(FF + ["-i", src, "-vf", f, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W).astype(np.int16)


J = os.path.join(O, "sharp.jsonl")
HAVE = {(r["clip"], r["variant"]) for r in map(json.loads, open(J))} if os.path.exists(J) else set()
for stem in sys.argv[3:]:
    src = os.path.join(D, stem + "-u00.mp4")
    x, y, w, h = PATCH
    y0 = yplane(src, None)[y : y + h, x : x + w]
    for tag, vf in V.items():
        out = os.path.join(O, f"{stem}-{tag}.mp4")
        if (stem, tag) in HAVE:
            continue
        cmd = FF + ["-i", src] + (["-vf", vf] if vf else [])
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264, "-r", "24", "-an", out]
        subprocess.run(cmd, check=True)
        a, _, n = shimmer_map(out)
        row = {"clip": stem, "variant": tag, "vf": vf, "S": round(patch_mean(a, PATCH), 4), "F": round(flick(out)["still_quarter"], 4)}
        if vf:
            d = yplane(src, vf)[y : y + h, x : x + w] - y0
            row["patch_px_share"] = {k: round(float((d == k).mean()), 3) for k in (-2, -1, 0, 1, 2)}
            row["patch_mean_shift"] = round(float(d.mean()), 3)
        with open(os.path.join(O, "sharp.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        print("T1923 SHARP " + json.dumps(row), flush=True)

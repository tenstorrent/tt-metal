#!/usr/bin/env python3
"""task 1446: frame-step rows for the hitch read of a tracking-shot clip (the measure of tt-project/t1429/steps1429.py:
the whole-frame step series at half size, mean abs luma change frame to frame, over the clip's median).
python -I hitch1446.py OUT.json NAME=CLIP.mp4 ...
A clip 1000 or more pixels wide is halved (2x2 mean); a smaller one (the 672x384 render) is read at its own size.
Step of frame n = change from frame n-1 to frame n (frames count from 0). Luma is the Y plane as stored."""
import json
import subprocess
import sys

import numpy as np

FR = (52, 60, 76, 84, 108)  # task 1445: the device clip jumps at 60, 84 and 108 (1.50 1.44 1.38) and not at 52 and 76
LIMIT = 1.61  # task 1445's limit for a hitch


def luma(path):
    o = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(o[0]), int(o[1])
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (w * h)
    assert n and len(raw) == n * w * h, f"{path}: {len(raw)} bytes is not whole {w}x{h} frames"
    return np.frombuffer(raw, np.uint8).reshape(n, h, w), w, h


def rows(name, path):
    y, w, h = luma(path)
    halved = w >= 1000
    hs = [(f.reshape(h // 2, 2, w // 2, 2).mean((1, 3), dtype=np.float32) if halved else f.astype(np.float32)) for f in y]
    st = np.array([float(np.abs(hs[i + 1] - hs[i]).mean()) for i in range(len(hs) - 1)])
    med = float(np.median(st))
    r = st / med
    at = {}
    for f in FR:
        if f + 2 <= len(y) - 1:
            at[f] = [round(float(r[k - 1]), 3) for k in range(f - 2, f + 3)]
    comb = [float(r[f - 1]) for f in range(36, len(y), 24)]
    over = [int(i) + 1 for i in np.nonzero(r > LIMIT)[0]]
    return {"name": name, "clip": path, "frames": int(len(y)), "size": f"{w}x{h}", "halved": halved, "step_median": round(med, 4),
            "step_over_median_at": at, "max_over_median": round(float(r.max()), 3), "max_at_frame": int(r.argmax()) + 1,
            "min_over_median": round(float(r.min()), 3), "frames_over_limit": over, "limit": LIMIT,
            "mean_at_36_plus_24k": round(float(np.mean(comb)), 3) if comb else None, "frames_36_plus_24k": list(range(36, len(y), 24)),
            "mean_y": {str(i): round(float(y[i].mean()), 2) for i in (0, 8, 24) if i < len(y)},
            "step_over_median": [round(float(v), 3) for v in r]}


out, clips = sys.argv[1], sys.argv[2:]
res = []
for c in clips:
    name, path = c.split("=", 1)
    a = rows(name, path)
    res.append(a)
    blocks = " | ".join("%d: %s" % (f, " ".join(("[%.2f]" if j == 2 else "%.2f") % v for j, v in enumerate(vs))) for f, vs in a["step_over_median_at"].items())
    ov = a["frames_over_limit"]
    print("NOTE %s (%d frames %s): %s; max %.2f at frame %d; over %.2f: %s; mean at 36+24k %s" % (
        name, a["frames"], a["size"], blocks, a["max_over_median"], a["max_at_frame"], LIMIT,
        (",".join(map(str, ov[:14])) + ("..." if len(ov) > 14 else "")) if ov else "none", a["mean_at_36_plus_24k"]))
    print("   %s: step median %.4f (%s), min/median %.2f, mean Y at frames 0/8/24: %s; clip %s" % (
        name, a["step_median"], "half size, 2x2 mean" if a["halved"] else "own size", a["min_over_median"],
        "/".join("%.1f" % a["mean_y"][k] for k in a["mean_y"]), path))
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
import os

os.replace(out + ".tmp", out)

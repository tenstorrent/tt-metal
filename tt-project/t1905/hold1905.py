#!/usr/bin/env python3
# Task 1905: how the first and last frame of each clip meet the start and last picture (PSNR on luma, dB).
# usage: hold1905.py <data dir>   -> prints one JSON line a clip, writes rows/hold.json
import json, subprocess, sys, pathlib
import numpy as np

D = pathlib.Path(sys.argv[1])
W, H = 672, 384


def grey(args):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", *args, "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float64)


def psnr(a, b):
    m = ((a - b) ** 2).mean()
    return 99.0 if m == 0 else round(float(10 * np.log10(255.0 ** 2 / m)), 2)


out = {}
for clip in sorted((D / "clips").glob("*.mp4")):
    arm = {"a": "owl", "b": "room"}[clip.stem[0]]
    fr = grey(["-i", str(clip)])
    first = grey(["-i", str(D / "kit/in" / arm / "first.jpg"), "-frames:v", "1"])[0]
    last = grey(["-i", str(D / "kit/in" / arm / "last.jpg"), "-frames:v", "1"])[0]
    out[clip.stem] = {"frames": len(fr), "first_psnr": psnr(fr[0], first), "last_psnr": psnr(fr[-1], last),
                      "last_frame_vs_first_picture": psnr(fr[-1], first), "luma_first": round(float(fr[0].mean()), 1),
                      "luma_mid": round(float(fr[len(fr) // 2].mean()), 1), "luma_last": round(float(fr[-1].mean()), 1),
                      "luma_first_picture": round(float(first.mean()), 1), "luma_last_picture": round(float(last.mean()), 1)}
    print(clip.stem, json.dumps(out[clip.stem]))
(D / "rows" / "hold.json").write_text(json.dumps(out, indent=1))

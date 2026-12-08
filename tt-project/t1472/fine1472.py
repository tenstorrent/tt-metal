#!/usr/bin/env python3
"""fine1472.py START.png LABEL=clip.mp4 ...: perframe.py's detail, still-pixel luma and still-pixel flicker
(same formulas, MARGIN 16) to 4 decimals, per window, at the rule's frames, and R over S per export arm.
Labels are S-<arm> and R-<arm>. Task 1472, rule lines XD and XK: the 2-decimal prints leave cells near the line open."""
import json, math, subprocess, sys
import numpy as np
from PIL import Image

M = 16
WIN = {"whole": None, "cheek": (740, 405, 170, 160), "mouth": (490, 600, 330, 140), "wall": (1180, 420, 140, 192)}
FR = (8, 24, 48, 120)


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


pic, specs = sys.argv[1], sys.argv[2:]
res = {}
for spec in specs:
    lab, c = spec.split("=", 1)
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,color_range", "-of", "json", c],
                                  capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (w * h)
    Y8 = np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)
    rgb = np.asarray(Image.open(pic).convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
    yp0 = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if not full:
        yp0 = 16 + yp0 * 219 / 255
    for wn, box in WIN.items():
        if box is None:
            Y, yp = Y8[:, M:-M, M:-M].astype(np.float32), yp0[M:-M, M:-M]
        else:
            bx, by, bw, bh = box
            Y, yp = Y8[:, by:by + bh, bx:bx + bw].astype(np.float32), yp0[by:by + bh, bx:bx + bw]
        still = np.abs(blur(Y[24]) - blur(Y[8])) < 3
        lp = lap(yp)
        res[(lab, wn)] = dict(
            still=float(still.mean()),
            fl=float(np.mean([np.abs(Y[i + 1] - Y[i])[still].mean() for i in range(24, n - 1, 4)])),
            det=[lap(Y[f]) / lp for f in FR], lum=[float((Y[f] - yp)[still].mean()) for f in (0,) + FR])
    print("read", lab, n, "frames", flush=True)
arms = [l[2:] for l in dict.fromkeys(l for l, _ in res) if l.startswith("S-")]
for wn in WIN:
    print(f"window {wn}: flicker S, R, R/S; detail R/S at frames {FR}; detail S; detail R")
    for a in arms:
        S, R = res[("S-" + a, wn)], res[("R-" + a, wn)]
        print(f"  {a:6} flicker {S['fl']:.4f} {R['fl']:.4f} {R['fl'] / S['fl']:.4f}  detail R/S "
              + " ".join(f"{r / s:.4f}" for r, s in zip(R["det"], S["det"]))
              + "  S " + " ".join(f"{v:.4f}" for v in S["det"]) + "  R " + " ".join(f"{v:.4f}" for v in R["det"])
              + f"  still S {S['still']:.3f} R {R['still']:.3f}")
json.dump({f"{l}|{w}": v for (l, w), v in res.items()}, open(sys.argv[0].replace(".py", ".json") if False else "/home/smarton/fasth3/data/t1472/fine1472.json", "w"), indent=1)

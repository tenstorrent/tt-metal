"""t997: do the keyframe jobs of the t2va check hold their given frames? PSNR of each clip's first and last decoded
frame against the fixture's first.png / last.png, dense beside the default (last-frame jobs are given last.png only).
Usage: fasth3-cpu python -I anchork.py   -> prints one line a clip, writes <data>/k/post/anchor.txt
"""
import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/home/smarton/fasth3/data/t979")
OUT = DATA / "out-land-2a13c065d651"
CASES = {c["seed"]: c for c in json.loads((DATA / "fixtures-cam/cases.json").read_text())}


def psnr(a, b):
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0**2 / max(mse, 1e-9))


def ends(mp4):
    cap = cv2.VideoCapture(str(mp4))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames = [frames[0], f] if frames else [f]
    return frames[0], frames[-1]


lines = []
for cell in sorted(p.name for p in OUT.iterdir() if p.name.startswith("t2va-mystic-")):
    for seed in (0, 1, 2):
        row = [f"{cell} s{seed}:"]
        for arm in ("dense", "default"):
            first, last = ends(OUT / cell / f"{arm}_s{seed}.mp4")
            row.append(f"{arm} first {psnr(first, cv2.imread(CASES[seed]['first'])):.1f} dB, last {psnr(last, cv2.imread(CASES[seed]['last'])):.1f} dB;")
        lines.append(" ".join(row))
(DATA / "k/post/anchor.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

"""t997: fine detail of the default against dense, per pair of the v1tm025 re-run (is the default's picture softer?).

The look found a prop whose print is softer with the default on one prompt (the drink can of seed 4243, image jobs).
This gives the look a number per pair: the mean gradient of the luma (|dx| + |dy|, every 6th frame at full size) of
the default over dense's,
  frame   over the whole frame and all sampled frames;
  window  the lowest of the 16 windows (4x4 grid, 336x192) that carry detail in dense (a window under a quarter of
          dense's frame mean is left out: sky, blur), with its place (column, row from the top left);
  late    the same lowest window over the last 40% of the clip only (where a raised prop sits).
1.00 is level; under 1 the default has less fine detail there. A first pass beside the look, never a verdict: with
five sparse steps (8-step cells) the two arms draw different detail, so a window can differ either way.
Writes <root>/m025/post/soft.json and soft.txt (root /home/smarton/fasth3/data/t979); a rerun keeps what it has.
T997_SOFT_CLIPS and T997_SOFT_POST move the clips folder and the output folder (the 20-seed extension, postx20.sh).
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t997/soft025.py
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

W, H, EVERY, GX, GY = 1344, 768, 6, 4, 4
CLIPS = Path(os.environ.get("T997_SOFT_CLIPS") or "/home/smarton/fasth3/data/t979/out-land-bc83f80b9d3c")
POST = Path(os.environ.get("T997_SOFT_POST") or "/home/smarton/fasth3/data/t979/m025/post")
OUT = POST / "soft.json"


def grad(mp4):
    """Per sampled frame and window: the mean of |dx| + |dy| of the luma. Shape (frames, GY, GX)."""
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(mp4), "-an", "-vf", f"select=not(mod(n\\,{EVERY}))", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W).astype(np.float32)
    g = np.zeros_like(y)
    g[:, :, 1:] += np.abs(np.diff(y, axis=2))
    g[:, 1:, :] += np.abs(np.diff(y, axis=1))
    return g.reshape(len(y), GY, H // GY, GX, W // GX).mean(axis=(2, 4))


def lowest(d, a):
    """The lowest default/dense ratio over the windows that carry detail in dense: (ratio, column, row)."""
    d, a = d.mean(axis=0), a.mean(axis=0)
    keep = d >= 0.25 * d.mean()
    r = np.where(keep, a / np.maximum(d, 1e-6), np.inf)
    j = int(np.argmin(r))
    return [round(float(r.flat[j]), 3), j % GX, j // GX]


def main():
    have = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cell in sorted(p.name for p in CLIPS.iterdir() if p.is_dir()):
        for dense in sorted((CLIPS / cell).glob("dense_s*.mp4")):
            seed = dense.stem.split("_s")[1]
            arm = dense.with_name(f"default_s{seed}.mp4")
            if f"{cell} {seed}" in have or not arm.exists():
                continue
            d, a = grad(dense), grad(arm)
            n = min(len(d), len(a))
            d, a, late = d[:n], a[:n], int(n * 0.6)
            have[f"{cell} {seed}"] = {"frame": round(float(a.mean() / d.mean()), 3), "window": lowest(d, a), "late": lowest(d[late:], a[late:])}
            OUT.write_text(json.dumps(have, indent=1))
    lines = ["pair                                   frame   window (col,row)   late window (col,row)"]
    for key, v in sorted(have.items()):
        lines.append(f"{key:38s} {v['frame']:5.3f}   {v['window'][0]:5.3f} ({v['window'][1]},{v['window'][2]})      {v['late'][0]:5.3f} ({v['late'][1]},{v['late'][2]})")
    for cell in sorted({k.split()[0] for k in have}):
        f = [v["frame"] for k, v in have.items() if k.split()[0] == cell]
        lines.append(f"cell {cell:33s} {sum(f) / len(f):5.3f}   (mean of {len(f)} pairs; lowest pair {min(f):5.3f})")
    (POST / "soft.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

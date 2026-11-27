"""t772: frame-by-frame look at one arm against dense. Prints per clip the mean, 5th percentile and minimum of the
per-frame PSNR and the frame where it is lowest, and writes one sheet per task: for every seed, dense over the arm at
the worst frame and at 4 evenly spaced frames.
  frames772.py <cell> <arm> [--root /home/smarton/fasth3/data/t772/out]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from eval772 import H, W, frames  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("arm")
ap.add_argument("--root", default="/home/smarton/fasth3/data/t772/out")
a = ap.parse_args()
root = Path(a.root)
dense, arm = root / a.cell / "dense", root / a.cell / a.arm
tw, th = W // 4, H // 4
for task in ("t2v", "fl2v"):
    rows = []
    for clip in sorted(arm.glob(f"{task}_s*.mp4")):
        ref = dense / clip.name
        if not ref.exists():
            continue
        d = [f.reshape(H, W, 3) for f in frames(ref)]
        s = [f.reshape(H, W, 3) for f in frames(clip)]
        n = min(len(d), len(s))
        p = np.array([10 * np.log10(255.0**2 / max(float(np.mean((d[i] - s[i]) ** 2)), 1e-9)) for i in range(n)])
        worst = int(p.argmin())
        print(
            f"{a.cell} {a.arm} {clip.stem}: frames {n}, PSNR per frame mean {p.mean():.2f}, p5 {np.percentile(p, 5):.2f},"
            f" min {p.min():.2f} at frame {worst}, first {p[0]:.2f}, last {p[-1]:.2f}",
            flush=True,
        )
        picks = [worst] + [round(k * (n - 1) / 3) for k in range(4)]
        top = np.concatenate([d[i][::4, ::4] for i in picks], axis=1)
        bot = np.concatenate([s[i][::4, ::4] for i in picks], axis=1)
        rows.append(np.concatenate([top, bot], axis=0))
    if rows:
        out = root / "stills" / f"{a.cell}_{a.arm}_{task}_frames.png"
        out.parent.mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0).astype(np.uint8)).save(out)
        print(f"sheet {out} (per seed: dense over {a.arm}; columns: worst frame, then 4 evenly spaced)")

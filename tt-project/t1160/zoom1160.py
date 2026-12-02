"""Closer views of post1160.py's stills for the worker's own read of the crops (task #1160). Added after the rule;
it decides nothing by itself.

  zoom1160.py <out folder> <pair> [<pair> ...]

Reads stills/<pair>.f<NNN>.<hf|lx>.png (the decoded served export) and writes under zoom/:
  <pair>.<window>.f<NNN>.png       HyperFlow | LightX2V, the middle 96 pixels of the rule's window, 8x nearest-neighbour
  <pair>.<window>.f<NNN>.lap.png   HyperFlow | LightX2V, |Laplacian of luma| x 6 over the whole window, 4x
Prints, for the whole frame, where the Laplacian energy sits: on the edges both clips share (top 20 % of the mean
blurred gradient of the two frames) or on the flat half (bottom 50 %).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WINDOWS = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}
FRAMES = (24, 120)


def luma(a):
    a = a.astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def lap(y):
    return y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4 * y[1:-1, 1:-1]


def blur(y, n=2):
    for _ in range(n):
        y = (y + np.roll(y, 1, 0) + np.roll(y, -1, 0) + np.roll(y, 1, 1) + np.roll(y, -1, 1)) / 5
    return y


def grad(y):
    y = blur(y)
    return np.hypot(y[1:-1, 2:] - y[1:-1, :-2], y[2:, 1:-1] - y[:-2, 1:-1])


def up(a, k):
    return np.asarray(Image.fromarray(a).resize((a.shape[1] * k, a.shape[0] * k), Image.NEAREST))


def main():
    out = Path(sys.argv[1])
    (out / "zoom").mkdir(exist_ok=True)
    for pair in sys.argv[2:]:
        for i in FRAMES:
            f = {t: np.asarray(Image.open(out / "stills" / f"{pair}.f{i:03d}.{t}.png").convert("RGB")) for t in ("hf", "lx")}
            y = {t: luma(f[t]) for t in f}
            l = {t: lap(y[t]) for t in f}
            g = (grad(y["hf"]) + grad(y["lx"])) / 2
            edge, flat = g >= np.quantile(g, 0.8), g <= np.quantile(g, 0.5)
            e = {t: (float((l[t][edge] ** 2).mean()), float((l[t][flat] ** 2).mean()), float(l[t].var())) for t in f}
            print(f"{pair} f{i}: Laplacian energy (served export) on shared edges hf {e['hf'][0]:.1f} lx {e['lx'][0]:.1f} "
                  f"ratio {e['lx'][0] / e['hf'][0]:.3f}; on the flat half hf {e['hf'][1]:.2f} lx {e['lx'][1]:.2f} "
                  f"ratio {e['lx'][1] / e['hf'][1]:.3f}; whole frame variance hf {e['hf'][2]:.1f} lx {e['lx'][2]:.1f} "
                  f"ratio {e['lx'][2] / e['hf'][2]:.3f}; share of the whole-frame energy on the edges hf "
                  f"{(l['hf'][edge] ** 2).sum() / (l['hf'] ** 2).sum():.2f} lx {(l['lx'][edge] ** 2).sum() / (l['lx'] ** 2).sum():.2f}")
            for wn, (x0, y0, side) in WINDOWS.items():
                key = wn.replace(" ", "-")
                q = side // 4
                mid = [up(f[t][y0 + q : y0 + 3 * q, x0 + q : x0 + 3 * q], 8) for t in ("hf", "lx")]
                Image.fromarray(np.concatenate(mid, axis=1)).save(out / "zoom" / f"{pair}.{key}.f{i:03d}.png")
                maps = []
                for t in ("hf", "lx"):
                    m = (np.abs(lap(y[t][y0 : y0 + side, x0 : x0 + side])) * 6).clip(0, 255).astype(np.uint8)
                    maps.append(up(np.stack([m] * 3, axis=-1), 4))
                Image.fromarray(np.concatenate(maps, axis=1)).save(out / "zoom" / f"{pair}.{key}.f{i:03d}.lap.png")


if __name__ == "__main__":
    main()

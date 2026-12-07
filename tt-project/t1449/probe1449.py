"""Task 1449: where a two-pass clip gains its chroma, read from the latents with no decode.

A linear probe (24 latent channels + 1 -> Y, U, V of the BT.601 TV-range picture, per latent pixel) is fitted on the
start picture's own VAE latent (the keyframe) against the picture at the latent's size. Applied to any latent of the
run it gives that latent's colours, to first order; each row is the chroma strength (mean |U,V - 128|) of a latent
frame over the picture's, both through the same probe, and the least-squares gain of U and of V on the picture's.

    python -I probe1449.py PICTURE KEYFRAME.npy NAME=LATENT.npy ...     (latents [1, C, T, h, w] or [C, T, h, w])
A latent of another size than the keyframe is probed with the same weights against the picture at its own size.
"""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sat1449 import cover  # noqa: E402


def picture(pic, w, h, f=16):
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w * f, h * f), dtype=np.float64) / 255
    rgb = rgb.reshape(h, f, w, f, 3).mean((1, 3))
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack(
        [16 + 219 * y, 128 + 224 * 0.5 * (b - y) / (1 - 0.114), 128 + 224 * 0.5 * (r - y) / (1 - 0.299)], -1
    )


def lat(path):
    a = np.load(path).astype(np.float64)
    return a[0] if a.ndim == 5 else a


def chroma(yuv):
    return np.hypot(yuv[..., 1] - 128, yuv[..., 2] - 128).mean()


def gain(a, p):
    a, p = a - 128, p - 128
    return (a * p).sum() / (p * p).sum()


def main():
    pic, key = sys.argv[1], lat(sys.argv[2])
    c, _, h, w = key.shape
    x = np.concatenate([key[:, 0].reshape(c, -1).T, np.ones((h * w, 1))], 1)
    target = picture(pic, w, h).reshape(-1, 3)
    weights, *_ = np.linalg.lstsq(x, target, rcond=None)
    fit = x @ weights
    print(
        f"probe fit on the keyframe {w}x{h}: residual rms Y {np.sqrt(((fit - target) ** 2).mean(0))[0]:.2f} U {np.sqrt(((fit - target) ** 2).mean(0))[1]:.2f} V {np.sqrt(((fit - target) ** 2).mean(0))[2]:.2f}; chroma of the fit / picture {chroma(fit) / chroma(target):.3f}"
    )
    print(f"{'latent':22s} per latent frame: chroma / picture | U gain | V gain | Y - picture")
    for arg in sys.argv[3:]:
        name, path = arg.split("=", 1)
        a = lat(path)
        _, t, hh, ww = a.shape
        ref = picture(pic, ww, hh).reshape(-1, 3)
        base = np.concatenate([ref, np.ones((hh * ww, 1))], 1)
        # the picture through the probe at this size: the keyframe's own fit when the sizes agree
        own = fit if (hh, ww) == (h, w) else ref
        rows = []
        for i in range(t):
            p = np.concatenate([a[:, i].reshape(c, -1).T, np.ones((hh * ww, 1))], 1) @ weights
            rows.append(
                (
                    chroma(p) / chroma(own),
                    gain(p[:, 1], own[:, 1]),
                    gain(p[:, 2], own[:, 2]),
                    p[:, 0].mean() - own[:, 0].mean(),
                )
            )
        r = np.array(rows)
        print(
            f"{name:22s} "
            + " | ".join(" ".join(f"{v:{'+5.1f' if k == 3 else '5.3f'}}" for v in r[:, k]) for k in range(4))
        )


main()

#!/usr/bin/env python3
"""lat1449.py: latent rows of a two-pass clip by stage (small pass, upscaled hand-over, final), per latent frame.

lat1449.py twins            the 22-frame twins of task 1342 (as served, speed switches off) against the authors' code
lat1449.py clip <stem>...   <stem>.small.npy, <stem>.up.npy, <stem>.lat.npy of a clip of this task's driver

Per latent frame: the least-squares gain of one latent on another over the low band (4x4 block means, each channel's
mean removed) and the ratio of the channel-mean vectors' lengths. A chroma gain is a low-band gain: it reads > 1."""
import sys
import numpy as np

R = "/home/smarton/fasth3/data/t1342"


def unpatch(rows, h, w):
    t = rows.shape[0] // (h * w // 4)
    a = rows.reshape(t, h // 2, w // 2, 24, 2, 2).transpose(3, 0, 1, 4, 2, 5)
    return a.reshape(24, t, h, w)


def low(a, k=4):
    c, t, h, w = a.shape
    return a[:, :, : h // k * k, : w // k * k].reshape(c, t, h // k, k, w // k, k).mean((3, 5))


def up2(a, h, w):  # nearest resize of the low band of a small latent onto the full grid's low band
    c, t, hh, ww = a.shape
    yi = (np.arange(h) * hh // h).clip(0, hh - 1)
    xi = (np.arange(w) * ww // w).clip(0, ww - 1)
    return a[:, :, yi][:, :, :, xi]


def gain(a, b):
    """Per latent frame: gain of a on b over the low band, and |channel means of a| / |channel means of b|."""
    la, lb = low(a), low(b)
    if la.shape != lb.shape:
        lb = up2(lb, la.shape[2], la.shape[3])
    out = []
    for t in range(la.shape[1]):
        x, y = la[:, t], lb[:, t]
        xm, ym = x.mean((1, 2), keepdims=True), y.mean((1, 2), keepdims=True)
        g = float(((x - xm) * (y - ym)).sum() / ((y - ym) ** 2).sum())
        m = float(np.linalg.norm(xm) / np.linalg.norm(ym))
        out.append((g, m))
    return out


def row(label, pairs, pick):
    print(f"  {label:34s}", " ".join(f"{p[pick]:6.3f}" for p in pairs))


def twins():
    ref = {
        s: np.load(f"{R}/ref/ex4-s44-f22-card/{n}-video.npy")[0]
        for s, n in (("small", "p1-latent"), ("up", "p2-up"), ("final", "p2-latent"))
    }
    arms = {"authors": ref}
    for a in ("srv", "full"):
        lat = unpatch(np.load(f"{R}/out/{a}/{a}-card.lat.npy"), 48, 84)
        arms[a] = {
            "small": unpatch(np.load(f"{R}/out/{a}/{a}-card.p1.npy"), 32, 56),
            "up": unpatch(np.load(f"{R}/out/{a}/{a}-card.up.npy"), 48, 84),
            "final": lat[:, -7:],
        }
    print("22-frame twins, latent frames 0-6: low-band gain (first block), channel-mean length ratio (second)")
    for pick in (0, 1):
        for a in ("srv", "full"):
            for s in ("small", "up", "final"):
                row(f"{a} on authors, {s}", gain(arms[a][s], ref[s]), pick)
        for a in arms:
            row(f"{a}: up on small", gain(arms[a]["up"], arms[a]["small"]), pick)
            row(f"{a}: final on up", gain(arms[a]["final"], arms[a]["up"]), pick)
            row(f"{a}: final on small", gain(arms[a]["final"], arms[a]["small"]), pick)
        print()


def clip(stems):
    fr = [0, 1, 2, 3, 4, 6, 9, 15, 30, 50, 71]
    for stem in stems:
        small = unpatch(np.load(stem + ".small.npy"), 32, 56)
        up = unpatch(np.load(stem + ".up.npy"), 48, 84)
        lat = unpatch(np.load(stem + ".lat.npy"), 48, 84)[:, -up.shape[1] :]
        print(stem.rsplit("/", 1)[-1], "latent frames", " ".join(f"{f:6d}" for f in fr if f < up.shape[1]))
        for label, a, b in (("up on small", up, small), ("final on up", lat, up), ("final on small", lat, small)):
            g = gain(a, b)
            for pick, what in ((0, "low-band gain"), (1, "channel-mean ratio")):
                row(f"{label}, {what}", [g[f] for f in fr if f < len(g)], pick)


if __name__ == "__main__":
    twins() if sys.argv[1] == "twins" else clip(sys.argv[2:])

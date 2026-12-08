#!/usr/bin/env python3
"""shift1449.py <stem of the as-served clip> [<stem of a fix clip>]: what the refine pass does to each latent frame's
mean per channel (final minus hand-off), from <stem>.up.npy and <stem>.lat.npy of this task's driver.
Per latent frame t: |shift| (length over the 24 channels), its cosine with the mean shift of frames 1 to the end,
and the frame-to-frame step of the means before (hand-off) and after (final). Says whether one shift for all frames
past the first would do what the per-frame restore does, and which of the two series is the rougher in time."""
import sys

import numpy as np

CH = 24


def means(rows, block):
    t = rows.shape[0] // block
    return rows[: t * block].reshape(t, block, CH, rows.shape[1] // CH).mean((1, 3), dtype=np.float64)


def read(stem):
    up, lat = np.load(stem + ".up.npy"), np.load(stem + ".lat.npy")
    block = lat.shape[0] - up.shape[0]  # the start picture's rows come first in the final latent
    return means(up, block), means(lat[block:], block), means(lat[:block], block)[0]


def rough(m):
    return float(np.linalg.norm(np.diff(m[1:], axis=0), axis=1).mean())


for stem in sys.argv[1:]:
    up, fin, pic = read(stem)
    d = fin - up
    mean = d[1:].mean(0)
    n = np.linalg.norm(d, axis=1)
    cos = d @ mean / (n * np.linalg.norm(mean) + 1e-12)
    res = np.linalg.norm(d[1:] - mean, axis=1)
    print(stem.rsplit("/", 1)[-1], f"latent frames {len(up)}")
    print(
        "  |final - hand-off| of the frame means, frames 0 1 2 4 8 24 48 last: "
        + " ".join(f"{n[t]:.4f}" for t in (0, 1, 2, 4, 8, 24, 48, len(n) - 1))
    )
    print(
        "  cosine with the mean shift of frames 1 on:                         "
        + " ".join(f"{cos[t]:.3f}" for t in (0, 1, 2, 4, 8, 24, 48, len(n) - 1))
    )
    print(
        f"  mean shift of frames 1 on: length {np.linalg.norm(mean):.4f}; what one shift leaves per frame: mean "
        f"{res.mean():.4f}, largest {res.max():.4f} at frame {int(res.argmax()) + 1} "
        f"({res.mean() / np.linalg.norm(mean):.0%} of the shift)"
    )
    print(
        f"  frame-to-frame step of the frame means, frames 1 on: hand-off {rough(up):.4f}, final {rough(fin):.4f}, "
        f"the shift itself {rough(d):.4f}"
    )
    print(
        f"  frame 0: hand-off off the picture's own latent by {np.linalg.norm(up[0] - pic):.4f}, "
        f"final by {np.linalg.norm(fin[0] - pic):.4f}; length of the picture's mean vector {np.linalg.norm(pic):.4f}"
    )

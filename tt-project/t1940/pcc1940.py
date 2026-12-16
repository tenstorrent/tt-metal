#!/usr/bin/env python3
"""Task 1940: where the device's latents and the reference's (authors' code on CPU) part, stage by stage.

  pcc1940.py REF_DIR DEV_DIR [--tail N]

REF_DIR: the recipe run's folder (ref1940.py: p1-x-in-<n>-video.npy, p1-latent-video.npy, p2-up-video.npy,
p2-x-in-0-video.npy, p2-latent-video.npy), video layout (1, 24, F, H, W).
DEV_DIR: job c's recorder folder (step-0<n>-before<n>-video.npy: rows, the first F*H/2*W/2 are the video rows;
08/09: the upscale's input and output in video layout; 16: the final rows behind 2016 condition rows).
One line per stage that both sides have: PCC over all values, the mean of the 24 per-channel PCCs (blind to a
per-channel scale and offset), the same over the last N latent frames (the end pose; default 9), and the RMS of the
difference over the RMS of the reference. A stage one side lacks is named and left out. Read-only.
"""
import json
import os
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
ref_dir, dev_dir = args[0], args[1]
tail = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 9


def video(rows, f, h, w, skip=0):
    """Rows (tokens, 96) of the tree -> (1, 24, F, H, W); `skip` leading rows (condition pictures) dropped."""
    n = f * (h // 2) * (w // 2)
    rows = rows.reshape(-1, 96)[skip:skip + n].astype(np.float32)
    assert rows.shape[0] == n, (rows.shape, n)
    return rows.reshape(1, f, h // 2, w // 2, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, f, h, w)


def pcc(a, b):
    a = a.astype(np.float64).ravel() - a.mean(dtype=np.float64)
    b = b.astype(np.float64).ravel() - b.mean(dtype=np.float64)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def row(name, ref, dev):
    assert ref.shape == dev.shape, (name, ref.shape, dev.shape)
    chan = [pcc(ref[:, c], dev[:, c]) for c in range(ref.shape[1])]
    chan_tail = [pcc(ref[:, c, -tail:], dev[:, c, -tail:]) for c in range(ref.shape[1])]
    diff = float(np.sqrt(np.mean((ref.astype(np.float64) - dev) ** 2)) / np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    out = {"stage": name, "shape": list(ref.shape), "pcc": round(pcc(ref, dev), 5),
           "pcc_chan_mean": round(float(np.mean(chan)), 5), "pcc_chan_min": round(float(np.min(chan)), 5),
           f"pcc_tail{tail}": round(pcc(ref[:, :, -tail:], dev[:, :, -tail:]), 5),
           f"pcc_chan_mean_tail{tail}": round(float(np.mean(chan_tail)), 5), "rms_diff_over_ref": round(diff, 4),
           "ref_std": round(float(ref.std()), 4), "dev_std": round(float(dev.std()), 4)}
    print("PCC " + json.dumps(out))


def have(d, name):
    p = os.path.join(d, name)
    return p if os.path.isfile(p) else None


F, HS, WS, HF, WF = 72, 32, 56, 48, 84
# self-check of the layout: the device's own rows of the small pass against its upscale input
a, b = have(dev_dir, "10-06lowres_handoff_rows.a.0.npy"), have(dev_dir, "08-05_learned_upscale.a.0.npy")
if a and b:
    row("self-check: device rows of the small pass against the device's upscale input (expect 1.0 per channel)",
        np.load(b), video(np.load(a), F, HS, WS))

stages = [
    ("state after forward 1 (into forward 2)", "p1-x-in-1-video.npy", "step-01-before1-video.npy", "small"),
    ("state after forward 2 (into forward 3)", "p1-x-in-2-video.npy", "step-02-before2-video.npy", "small"),
    ("small pass end (the upscale's input)", "p1-latent-video.npy", "08-05_learned_upscale.a.0.npy", None),
    ("after the learned upscale", "p2-up-video.npy", "09-05_learned_upscale.o.npy", None),
    ("final latents (after the full-size forward)", "p2-latent-video.npy", "16-08_denoise_refine.a.3.npy", "full"),
]
for name, rf, df, kind in stages:
    r, d = have(ref_dir, rf), have(dev_dir, df)
    if not (r and d):
        print(f"PCC-MISSING {name}: " + ", ".join(x for x, p in ((rf, r), (df, d)) if not p))
        continue
    ref, dev = np.load(r), np.load(d)
    if kind == "small":
        dev = video(dev, F, HS, WS)
    elif kind == "full":
        dev = video(dev, F, HF, WF, skip=dev.reshape(-1, 96).shape[0] - F * (HF // 2) * (WF // 2))
    row(name, ref, dev)

# The model's own answer per small forward (the denoised prediction), which the shared start noise does not carry:
# the states above are 96 % and 86 % that noise. The reference keeps it (p1-x0-<n>); the device's follows from its
# states by the Euler step, x_next = x + (s_next - s) * (x - denoised) / s, so denoised = x - (x - x_next) * s / (s - s_next)
# (the state difference is scaled up 25 times for forward 1 and 9.3 times for forward 2: so is its rounding).
sig = have(ref_dir, "p1-sigmas.npy")
s = np.load(sig).astype(np.float64) if sig else np.array([1.0, 0.96, 0.857143, 0.0])
dev_x = {0: have(ref_dir, "p1-noise-video.npy"), 1: have(dev_dir, "step-01-before1-video.npy"),
         2: have(dev_dir, "step-02-before2-video.npy")}
for n in (0, 1):
    name = f"denoised prediction of forward {n + 1} (device: from its states {n} and {n + 1})"
    r = have(ref_dir, f"p1-x0-{n}-video.npy")
    if not (r and dev_x[n] and dev_x[n + 1]):
        print(f"PCC-MISSING {name}: " + ("the reference's p1-x0-%d-video.npy" % n if not r else "a device state"))
        continue
    x, x_next = (np.load(dev_x[k]) for k in (n, n + 1))
    x = x.astype(np.float64) if x.ndim == 5 else video(x, F, HS, WS).astype(np.float64)
    x_next = video(x_next, F, HS, WS).astype(np.float64)
    row(name, np.load(r), (x - (x - x_next) * s[n] / (s[n] - s[n + 1])).astype(np.float32))

"""Task 1462, Read Y of RULE.txt Addendum 11: head window PCC by latent frame at the three stages of the two-pass
recipe (pass-1 latents, upscaled latents, final latents), task 1342's CPU card run against its device twins and the
twins against each other. Numbers only; nothing is rendered and no frame is opened.

  stagecmp1462.py <the CPU run's folder> <the device clips' folder (out/)>

Layout and head window as in kfcmp1462.py (device rows put in ComfyUI's C, T, H, W; window x 240, y 328, w 224,
h 208 at 1344x768 in latent cells of 16 px, scaled by 2/3 at the small size).
"""
import sys
from pathlib import Path

import numpy as np

ref, out = Path(sys.argv[1]), Path(sys.argv[2])
HEAD = (240, 328, 224, 208)


def unrows(rows, C, F, H, W):
    return rows.reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W)


def pcc(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def head(W):
    x, y, w, h = (v * (W * 16 / 1344) / 16 for v in HEAD)
    return slice(int(y), int(np.ceil(y + h))), slice(int(x), int(np.ceil(x + w)))


for stage, cpu_name, dev_ext in (("pass-1 latents", "p1-latent-video.npy", "p1"),
                                 ("upscaled latents", "p2-up-video.npy", "up"),
                                 ("final latents", "p2-latent-video.npy", "lat")):
    cpu = np.load(ref / cpu_name, allow_pickle=False).astype(np.float64)[0]
    C, F, H, W = cpu.shape
    ys, xs = head(W)
    tw = {"CPU": cpu}
    for label in ("full", "srv"):
        rows = np.load(out / label / f"{label}-card.{dev_ext}.npy", allow_pickle=False).astype(np.float64)
        rows = rows.reshape(-1, rows.shape[-1])
        n = F * (H // 2) * (W // 2)
        if rows.shape[-1] == C * 4 and len(rows) >= n:  # the clip is the last rows; keyframe rows come first
            tw[label] = unrows(rows[-n:], C, F, H, W)
        else:
            print(f"not compared: {label}-card.{dev_ext}.npy has {rows.shape}, the CPU's {cpu.shape}")
    print(f"{stage} ({W * 16}x{H * 16}, {F} latent frames), head window rows {ys.start}-{ys.stop} cols {xs.start}-{xs.stop}")
    for a, b in (("CPU", "full"), ("CPU", "srv"), ("full", "srv")):
        if a in tw and b in tw:
            print(f"  {a} against {b}: head window PCC by latent frame "
                  + " ".join(f"{pcc(tw[a][:, f, ys, xs], tw[b][:, f, ys, xs]):.4f}" for f in range(F))
                  + " | whole frame " + " ".join(f"{pcc(tw[a][:, f], tw[b][:, f]):.4f}" for f in range(F)))

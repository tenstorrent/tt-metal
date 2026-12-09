#!/usr/bin/env python
"""t1565: why the export's band hold takes more out after the model trim than after its own gain. On one frame of
the s44 10 s 1344x768 pair: mean Cb and Cr about 128 of the picture, of the frame as decoded, after the model trim
(tip) and after the export's own gain (no band hold), over all pixels and over those the band hold counts
(Y, Cb and Cr each within TONE_MATCH_TOL of the picture)."""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1565")
import recompute1565 as r

W, H = 1344, 768
PICTURE = "/home/smarton/fasth3/data/t1520/frames/ex4-first-1344x768.png"
OFF = "/home/smarton/fasth3/data/t1482/out/v1th/v1th-ex4s-10-f8-2r-s44.yuv"
N = 25
off = np.array(np.memmap(OFF, np.uint8, "r").reshape(-1, H * 3 // 2, W)[:N])
image = Image.open(PICTURE).convert("RGB")
picture = np.asarray(image)
new, server = r.tree_trim(r.NEW), r.server_export()
trim = off.copy()
new.ChromaRampTrim(H, None, lambda line: None, picture)(trim)
gain = off.copy()
hold = server.ToneHold(image, server.TONE_HOLD_FRAMES, match=False)
for i in range(N):
    hold(gain[i:i + 1])
ref = server._yuv420p_frame(picture).astype(np.float32)


def planes(frame):
    f = frame.astype(np.float32)
    y = f[:H].reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    cb, cr = f[H:].reshape(2, H // 2, -1)
    return y, cb - 128, cr - 128


py, pcb, pcr = planes(ref)
print("hold gain", round(hold._cgain, 4))
for t in (8, 24):
    for name, clip in (("decoded", off), ("trim", trim), ("gain", gain)):
        y, cb, cr = planes(clip[t])
        ok = (np.abs(y - py) <= 6) & (np.abs(cb - pcb) <= 6) & (np.abs(cr - pcr) <= 6)
        mag, pmag = np.hypot(cb, cr), np.hypot(pcb, pcr)
        print(f"frame {t} {name:8s} counted {ok.mean():.3f}  all: Cb {cb.mean():+.2f} Cr {cr.mean():+.2f} (picture {pcb.mean():+.2f} {pcr.mean():+.2f})"
              f"  mag/pic {mag.mean() / pmag.mean():.4f} | counted: dCb {(cb - pcb)[ok].mean():+.3f} dCr {(cr - pcr)[ok].mean():+.3f}"
              f"  mag/pic {mag[ok].mean() / pmag[ok].mean():.4f} | not counted: mag/pic {mag[~ok].mean() / pmag[~ok].mean():.4f}")

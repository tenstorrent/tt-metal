# flip1203.py READ_DIR: the early-clip pose change and the mod-8 pattern of both chains (task #1203), from the
# <arm>-<reading>.npz files measure1203.py wrote (d = mean |Y[n+1]-Y[n]| on 336x192 grey, 971 per chain of 4x243 frames).
# Not part of RULE.txt (which leaves motion inside a clip out): reported beside its verdict.
import sys
import numpy as np

N = 243
for reading in ("raw", "pin-x264"):
    for arm in ("lx", "er"):
        try:
            z = np.load(f"{sys.argv[1]}/{arm}-{reading}.npz")
        except OSError:
            print(f"== {arm}-{reading}: no file")
            continue
        d, lv = z["d"], z["w_leaves"]
        print(f"== {arm}-{reading}: frame change d[i] = frame i to i+1")
        for k in range(4):
            c, w = d[N * k : N * k + N - 1], lv[N * k : N * k + N - 1]
            med = float(np.median(c[24:]))
            i = int(np.argmax(c[:24]))
            mod = [float(np.mean([c[j] for j in range(24, N - 1) if (j + 1) % 8 == m])) for m in range(8)]
            print(
                f" clip {k + 1}: d 0..15 [{' '.join(f'{x:.2f}' for x in c[:16])}]; max of first 24 = {c[i]:.2f} at frame"
                f" {i}>{i + 1} = {c[i] / med:.1f}x the median of frames 24.. ({med:.2f}); transitions over 3x median in"
                f" first 24: {int((c[:24] > 3 * med).sum())}; leaves flicker first 24 {w[:24].mean():.3f}, rest"
                f" {w[24:].mean():.3f}; d by later frame mod 8, frames 24..: [{' '.join(f'{x:.2f}' for x in mod)}]"
            )

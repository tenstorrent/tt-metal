# cad1203.py READ_DIR: cadence of the static-window flicker of both chains (task #1203), from the <arm>-<reading>.npz
# files measure1203.py wrote. w[i] = mean |Y[i+1]-Y[i]| inside the window (971 per chain of 4x243 frames). Prints, per
# arm, reading and window, the mean of w by (frame i+1) mod 8 over frames 24..242 of the four clips, and peak over floor.
# Not part of RULE.txt: reported beside its verdict.
import sys
import numpy as np

N = 243
for reading in ("raw", "x264", "pin-x264"):
    for arm in ("lx", "er"):
        z = np.load(f"{sys.argv[1]}/{arm}-{reading}.npz")
        for key in ("w_leaves", "w_sign_text"):
            w = z[key]
            rows = [[] for _ in range(8)]
            for k in range(4):
                for j in range(24, N - 1):
                    rows[(j + 1) % 8].append(w[N * k + j])
            m = [float(np.mean(r)) for r in rows]
            print(f"{arm}-{reading} {key}: by frame mod 8 [{' '.join(f'{x:.3f}' for x in m)}] peak/floor"
                  f" {max(m) / min(m):.1f} mean {np.mean(m):.3f}")

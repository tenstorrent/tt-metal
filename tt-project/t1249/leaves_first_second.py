# Task 1249: where in the "static leaves" window (0,270,192) the first-second (frames 0-23) movement sits, per arm.
# Reads the four timed exports; prints the window's number per 64x64 block and per frame. No clip is written.
import sys
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1249")
import numpy as np
import measure1249 as m

x0, y0, s = m.LEAVES
out = {}
for tok, lab in (("f4-eu", "one pass 4"), ("f4r2-2p", "4+2"), ("f3r3-2p", "3+3"), ("f6r2-2p", "6+2")):
    g = m.decode(m.clip(tok), "gray")
    win = g[:, y0:y0 + s, x0:x0 + s].astype(np.float32)
    d = win[1:] - win[:-1]
    d = np.abs(d - d.mean((1, 2), keepdims=True))
    first = d[:24]
    blocks = first.reshape(24, 3, 64, 3, 64).mean((0, 2, 4))
    late = d[24:].reshape(-1, 3, 64, 3, 64).mean((0, 2, 4))
    print(lab, "frames 0-23 whole", round(float(first.mean()), 3), "| by frame", [round(float(v), 2) for v in first.mean((1, 2))])
    print("   blocks 0-23 (rows top to bottom, columns left to right):", np.round(blocks, 2).tolist())
    print("   blocks 24 on:", np.round(late, 2).tolist())
    out[lab] = (blocks, late, first.mean((1, 2)))
b = out["one pass 4"]
for lab in ("4+2", "3+3", "6+2"):
    a = out[lab]
    print(lab, "ratio to one pass 4, blocks 0-23:", np.round(a[0] / b[0], 2).tolist())
    print(lab, "ratio, frames 0-7 / 8-23:", round(float(a[2][:8].mean() / b[2][:8].mean()), 2), round(float(a[2][8:].mean() / b[2][8:].mean()), 2))

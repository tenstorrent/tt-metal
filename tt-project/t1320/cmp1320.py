#!/usr/bin/env python3
"""cmp1320.py: task #1320. Two lossless decodes (1344x768 yuv420p) of the same latents, frame by frame.

  cmp1320.py A.yuv B.yuv [OUT.json]

Per phase p = frame mod 17: frames, frames that are not byte-equal, share of Y pixels that differ, their largest
difference, the mean of B - A on the Y plane, and the same share inside the sign-text window (1150, 300, 192).
Last line: CLEAN when no frame outside phases 0..4 (the five fade frames of a chunk join) differs.
"""
import json
import sys

import numpy as np

W, H = 1344, 768
FR = W * H * 3 // 2
X0, Y0, Q = 1150, 300, 192

a = np.memmap(sys.argv[1], np.uint8, "r").reshape(-1, FR)
b = np.memmap(sys.argv[2], np.uint8, "r").reshape(-1, FR)
assert a.shape == b.shape, (a.shape, b.shape)
out = {"a": sys.argv[1], "b": sys.argv[2], "frames": int(len(a)), "phase": {}}
outside = 0
print(f"A {sys.argv[1]}\nB {sys.argv[2]}\n{len(a)} frames")
print(f"{'phase':>5s} {'frames':>6s} {'differ':>6s} {'Y px differ':>11s} {'max':>4s} {'mean B-A':>9s} {'text px':>8s} {'chroma px':>9s}")
for p in range(17):
    n = nd = 0
    px = tx = cx = 0
    mx = 0
    sm = 0.0
    for t in range(p, len(a), 17):
        n += 1
        fa, fb = np.asarray(a[t]), np.asarray(b[t])
        if np.array_equal(fa, fb):
            continue
        nd += 1
        d = fb[:H * W].astype(np.int16) - fa[:H * W].astype(np.int16)
        px += int((d != 0).sum())
        mx = max(mx, int(np.abs(d).max()))
        sm += float(d.sum())
        tx += int((d.reshape(H, W)[Y0:Y0 + Q, X0:X0 + Q] != 0).sum())
        cx += int((fa[H * W:] != fb[H * W:]).sum())
    if p > 4:
        outside += nd
    row = {"frames": n, "differ": nd, "y_share": px / (n * H * W), "max": mx, "mean": sm / (n * H * W),
           "text_share": tx / (n * Q * Q), "chroma_share": cx / (n * H * W // 2)}
    out["phase"][str(p)] = row
    print(f"{p:5d} {n:6d} {nd:6d} {row['y_share']:11.4f} {mx:4d} {row['mean']:+9.4f} {row['text_share']:8.4f} {row['chroma_share']:9.4f}")
out["clean"] = outside == 0
print("CLEAN: no frame outside phases 0..4 differs" if outside == 0 else f"NOT CLEAN: {outside} frames outside phases 0..4 differ")
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)

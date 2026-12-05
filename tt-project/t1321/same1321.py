"""same1321.py A.yuv B.yuv: are two lossless 1344x768 yuv420p clips of 243 frames the same? Prints the share of equal
bytes, and per plane the mean and largest absolute difference and the PSNR of Y at frames 0, 8, 24, 120."""
import sys

import numpy as np

W, H, N = 1344, 768, 243
a = np.fromfile(sys.argv[1], np.uint8).reshape(N, H * 3 // 2, W)
b = np.fromfile(sys.argv[2], np.uint8).reshape(N, H * 3 // 2, W)
print(f"A {sys.argv[1]}\nB {sys.argv[2]}")
eq = 0
mx = 0
sm = 0.0
for i in range(N):
    d = np.abs(a[i].astype(np.int16) - b[i])
    eq += int((d == 0).sum())
    mx = max(mx, int(d.max()))
    sm += float(d.sum())
tot = a.size
print(f"equal bytes {100.0 * eq / tot:.4f}%  mean |A-B| {sm / tot:.5f}  largest {mx}")
for f in (0, 8, 24, 120, 242):
    d = a[f, :H].astype(np.float64) - b[f, :H]
    mse = float((d * d).mean())
    print(f"frame {f:3d}: Y mean |A-B| {np.abs(d).mean():.4f}  PSNR {'inf' if mse == 0 else f'{10 * np.log10(255 * 255 / mse):.2f}'} dB")

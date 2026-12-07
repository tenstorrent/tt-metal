#!/usr/bin/env python3
"""psnr1447.py REF.yuv NAME=CLIP.yuv ...: the first-pass row of task 1447, a twin against the reference of the same start
noise (the hfo clip), from the lossless yuv420p frames (1344x768), luma only. Per twin: PSNR in dB (255^2 over the mean
squared difference of the set) and PCC (Pearson, over all pixels of the set) for three sets: every frame of the whole
picture; frames 80-106 of the whole picture; frames 80-106 of the fur window 100,330,320,240. Then the PSNR of single
frames 0, 8, 24, 48, 96 (where the twin and the reference part)."""
import sys
import numpy as np
W, H = 1344, 768
X, Y, BW, BH = 100, 330, 320, 240
LO, HI = 80, 106
fs = W * H * 3 // 2
ref = np.memmap(sys.argv[1], np.uint8, "r").reshape(-1, fs)
class Acc:  # running sums for PSNR and PCC
    def __init__(self):
        self.n = self.sa = self.sb = self.saa = self.sbb = self.sab = self.sd = 0.0
    def add(self, a, b):
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        self.n += a.size; self.sa += a.sum(); self.sb += b.sum()
        self.saa += (a * a).sum(); self.sbb += (b * b).sum(); self.sab += (a * b).sum(); self.sd += ((a - b) ** 2).sum()
    def out(self):
        mse = self.sd / self.n
        cov = self.sab / self.n - self.sa * self.sb / self.n ** 2
        va, vb = self.saa / self.n - (self.sa / self.n) ** 2, self.sbb / self.n - (self.sb / self.n) ** 2
        return (10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0), cov / np.sqrt(va * vb)
print("twin against %s, luma, lossless frames: PSNR dB / PCC for all frames whole picture | frames %d-%d whole picture | "
      "frames %d-%d fur window %d,%d,%d,%d || PSNR of frames 0 8 24 48 96" % (sys.argv[1].split("/")[-1], LO, HI, LO, HI, X, Y, BW, BH))
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    c = np.memmap(path, np.uint8, "r").reshape(-1, fs)
    n = min(len(c), len(ref))
    allf, late, fur, single = Acc(), Acc(), Acc(), {}
    for t in range(n):
        a, b = c[t, :W * H].reshape(H, W), ref[t, :W * H].reshape(H, W)
        allf.add(a, b)
        if LO <= t <= HI:
            late.add(a, b)
            fur.add(a[Y:Y + BH, X:X + BW], b[Y:Y + BH, X:X + BW])
        if t in (0, 8, 24, 48, 96):
            one = Acc(); one.add(a, b); single[t] = one.out()[0]
    print("%-4s %.2f / %.4f | %.2f / %.4f | %.2f / %.4f || %s" % ((name,) + allf.out() + late.out() + fur.out()
          + (" ".join("%.1f" % single[t] for t in sorted(single)),)))

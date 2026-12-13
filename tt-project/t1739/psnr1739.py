"""psnr1739.py <seed> <a.yuv> <b.yuv>: PSNR and Pearson correlation of two raw frame files of one layout
(every sample, luma and chroma, 8 bit), b against a. One JSON line."""
import json, math, sys
import numpy as np
a = np.memmap(sys.argv[2], dtype=np.uint8, mode="r"); b = np.memmap(sys.argv[3], dtype=np.uint8, mode="r")
n = min(a.size, b.size); ch = 1 << 25
se = sa = sb = saa = sbb = sab = 0.0
for i in range(0, n, ch):
    x = a[i:i + ch][: n - i].astype(np.float64); y = b[i:i + ch][: n - i].astype(np.float64)
    d = x - y; se += float((d * d).sum()); sa += float(x.sum()); sb += float(y.sum())
    saa += float((x * x).sum()); sbb += float((y * y).sum()); sab += float((x * y).sum())
mse = se / n
va = saa - sa * sa / n; vb = sbb - sb * sb / n
print(json.dumps({"seed": int(sys.argv[1]), "samples": n, "same_size": a.size == b.size,
                  "psnr_db": None if mse == 0 else round(10 * math.log10(255.0 ** 2 / mse), 2),
                  "pcc": round((sab - sa * sb / n) / math.sqrt(va * vb), 4) if va > 0 and vb > 0 else None}))

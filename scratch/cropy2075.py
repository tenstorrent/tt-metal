"""Frame-difference crops, authors' fp32 VAE on CPU (top row) against our device decode (bottom row) of the same
latents (task 2075): |f(t) - f(t-1)| x 12 of the luma at the given frames, one region.
Use: cropy2075.py <regions-y.npz> <device.yuv> <region> <out.png> [t ...]"""
import sys

import numpy as np
from PIL import Image

w, h = 1344, 768
fs = w * h * 3 // 2
z = np.load(sys.argv[1])
mm = np.memmap(sys.argv[2], dtype=np.uint8, mode="r")
name, out = sys.argv[3], sys.argv[4]
ts = [int(v) for v in sys.argv[5:]] or [16, 17, 18, 19, 34, 35]
x0, x1, y0, y1 = (int(v) for v in z[f"box_{name}"])
au = z[f"y_out_{name}"].astype(np.float32)
dv = lambda t: np.asarray(mm[t * fs : t * fs + w * h]).reshape(h, w)[y0:y1, x0:x1].astype(np.float32)
row = lambda f: np.concatenate([np.clip(np.abs(f(t) - f(t - 1)) * 12, 0, 255) for t in ts], axis=1)
img = np.concatenate([row(lambda t: au[t]), row(dv)], axis=0).astype(np.uint8)
Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(out)
print(out, img.shape, "frames", ts)

# t1768 sheet: frames 0, 24, 120 of each seed (rows 44, 42, 43) from the pulled d2.npz files, half size, for one look.
# Use: sheet1768.py <out dir of the arm> <sheet.jpg>
import sys

import numpy as np
from PIL import Image

W, H = 1344, 768


def rgb(frame):
    y = frame[:H].astype(np.float32)
    u = frame[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    v = frame[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128.0
    c = (y - 16.0) * (255.0 / 219.0)
    k = 255.0 / 224.0
    a = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], axis=-1)
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


rows = []
for seed in (44, 42, 43):
    d = np.load(f"{sys.argv[1]}/s{seed}/d2.npz")
    idx = [int(i) for i in d["idx"]]
    rows.append(np.concatenate([rgb(d["yuv"][idx.index(n)])[::2, ::2] for n in (0, 24, 120)], axis=1))
Image.fromarray(np.concatenate(rows, axis=0)).save(sys.argv[2], quality=88)
print("SHEET", sys.argv[2])

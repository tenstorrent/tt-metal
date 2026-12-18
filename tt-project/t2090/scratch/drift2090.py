"""drift2090.py <first.png> <last.png> <clip.yuv...>: per clip, mean |luma - luma of frame 0| over the BG mask (rule of NOTES.md), max over frames and number of frames above 25."""
import sys, json
import numpy as np
from PIL import Image

W, H = 1344, 768
L = lambda p: np.asarray(Image.open(p).convert("L"), dtype=np.int16)
a, b = L(sys.argv[1]), L(sys.argv[2])
bg = (a > 24) & (b > 24) & (np.abs(a - b) <= 40)
fs = W * H * 3 // 2
for y in sys.argv[3:]:
    m = np.memmap(y, dtype=np.uint8, mode="r")
    n = min(243, m.size // fs)
    y0 = np.asarray(m[: W * H]).reshape(H, W)[bg].astype(np.int16)
    d = [
        float(np.abs(np.asarray(m[i * fs : i * fs + W * H]).reshape(H, W)[bg].astype(np.int16) - y0).mean())
        for i in range(n)
    ]
    d = np.array(d)
    print(
        json.dumps(
            {
                "clip": y.split("/")[-1],
                "max": round(d.max(), 1),
                "frames_over_25": int((d > 25).sum()),
                "first_over_25": int(np.argmax(d > 25)) if (d > 25).any() else None,
            }
        )
    )

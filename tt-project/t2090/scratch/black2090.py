"""black2090.py <first.png> <last.png> <clip.yuv> [frames=243] -> one JSON line: black verdict per rule in NOTES.md."""
import json, sys
import numpy as np
from PIL import Image

W, H = 1344, 768


def luma(p):
    return np.asarray(Image.open(p).convert("L"), dtype=np.int16)


def main(first, last, yuv, nf=243):
    a, b = luma(first), luma(last)
    bg = (a > 24) & (b > 24) & (np.abs(a - b) <= 40)
    n = int(bg.sum())
    fs = W * H * 3 // 2
    m = np.memmap(yuv, dtype=np.uint8, mode="r")
    nf = min(nf, m.size // fs)
    share, mean = [], []
    for i in range(nf):
        y = np.asarray(m[i * fs : i * fs + W * H]).reshape(H, W)[bg]
        share.append(float((y <= 24).mean()))
        mean.append(float(y.mean()))
    s = np.array(share)
    run = 0
    start = None
    for i, v in enumerate(s):
        run = run + 1 if v > 0.5 else 0
        if run == 12 and start is None:
            start = i - 11
    first20 = next((i for i, v in enumerate(s) if v > 0.2), None)
    print(
        json.dumps(
            {
                "clip": yuv.split("/")[-1],
                "bg_px": n,
                "black": start is not None,
                "black_from": start,
                "first_over_20": first20,
                "max_share": round(float(s.max()), 3),
                "share_last": round(share[-1], 3),
                "bg_mean_f0": round(mean[0], 1),
                "bg_mean_min": round(min(mean), 1),
                "share_every_20": [round(float(v), 2) for v in s[::20]],
                "mean_every_20": [round(v, 0) for v in mean[::20]],
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 243)

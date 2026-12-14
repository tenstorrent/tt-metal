# t1810, box side (CPU only): per seed one side-by-side clip, arm (a) left and arm (b) right, from the raw frames
# (frames.yuv, planar yuv420, BT.601, tv range) of drive1810.py. From tt-project/t1804/read1804.py (rgb_of, pair).
# Use: python pair1810.py <t1810/out>     writes <out>/read/twolevel-s<seed>.mp4
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
W, H = 1344, 768
PW, PH = 672, 384
SEEDS = (42, 43, 44)
ARMS = (("a", "(a) start picture as it is, level 128.5"), ("b", "(b) start picture dimmed, level 88.0"))
FONT = ImageFont.load_default(size=16)


def clip(arm, seed):
    a = np.memmap(OUT / arm / f"s{seed}" / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def rgb_of(fr):
    y = fr[:H].astype(np.float32)
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) for c in (u, v))
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    rgb = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(rgb).resize((PW, PH), Image.BILINEAR))


def main():
    rd = OUT / "read"
    rd.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        panels = [(f"s{s} {text}", clip(arm, s)) for arm, text in ARMS]
        n = min(len(c) for _, c in panels)
        bar = Image.new("RGB", (2 * PW, 26))
        d = ImageDraw.Draw(bar)
        for i, (text, _) in enumerate(panels):
            d.text((i * PW + 6, 3), text + " (raw clip)", fill=(255, 255, 255), font=FONT)
        bar = np.asarray(bar)
        path = rd / f"twolevel-s{s}.mp4"
        tmp = path.with_suffix(".tmp.mp4")
        with av.open(str(tmp), "w") as box:
            st = box.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt, st.options = 2 * PW, PH + 26, "yuv420p", {"crf": "20", "preset": "veryfast"}
            for i in range(n):
                fr = np.concatenate([bar, np.concatenate([rgb_of(c[i]) for _, c in panels], 1)], 0)
                for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                    box.mux(p)
            for p in st.encode():
                box.mux(p)
        tmp.rename(path)
        print(f"wrote {path} frames {n}")


main()

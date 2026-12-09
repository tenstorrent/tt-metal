#!/usr/bin/env python3
"""[t1622 copy of /home/smarton/chat-run/perframe.py: env BOXPX = x,y,w,h in the clip's own pixels, taken on the whole frame (the margin does not move or cut it); with nothing set it computes what the original does]
perframe.py START_PICTURE CLIP...: frames 0..24 against the start picture (cover-cropped, BT.601 luma mapped to the clip's
range; the clip's Y plane is read as stored, with no range stretch: until 12-05 it was read through -pix_fmt gray, which
stretched 16-235 to 0-255 and made every detail figure 1.36 times too high and every luma offset about 1 level too high): fine detail (variance of the Laplacian) as a share of the picture's, and the luma offset on pixels that stay put
(|frame 24 - frame 8| < 3 in a 5x5 mean); plus the flicker of still pixels (mean |frame n+1 - frame n|, frames 24..end)."""
import os, subprocess, sys, json, math
import numpy as np
from PIL import Image
pic, clips = sys.argv[1], sys.argv[2:]
M = int(os.environ.get("MARGIN", "16"))  # border left out of every figure: a service that stretches the picture keeps its edge line, a cover crop drops it
FR = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120]
def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))
def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
for c in clips:
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range", "-of", "json", c], capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (w * h); Y = np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w).astype(np.float32)
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if not full:
        yp = 16 + yp * 219 / 255
    Yf, ypf = Y, yp  # t1622: the whole frame, for BOXPX
    if M:
        Y = Y[:, M:-M, M:-M]; yp = yp[M:-M, M:-M]
    if os.environ.get("BOX"):  # x,y,w,h in 1344x768 units: figures for that window only (the fur, say)
        bx, by, bw, bh = [int(v) for v in os.environ["BOX"].split(",")]
        bx, bw = bx * w // 1344, bw * w // 1344; by, bh = by * h // 768, bh * h // 768
        Y = Y[:, by - M:by - M + bh, bx - M:bx - M + bw]; yp = yp[by - M:by - M + bh, bx - M:bx - M + bw]
    if os.environ.get("BOXPX"):  # t1622: x,y,w,h in the clip's own pixels (BOX gives the same window where its box lies inside the margin)
        bx, by, bw, bh = [int(v) for v in os.environ["BOXPX"].split(",")]
        assert 0 <= bx and bx + bw <= w and 0 <= by and by + bh <= h, f"BOXPX {os.environ['BOXPX']} is outside {w}x{h}"
        Y = Yf[:, by:by + bh, bx:bx + bw]; yp = ypf[by:by + bh, bx:bx + bw]
    still = np.abs(blur(Y[24]) - blur(Y[8])) < 3
    lp = lap(yp)
    fl = float(np.mean([np.abs(Y[i + 1] - Y[i])[still].mean() for i in range(24, n - 1, 4)]))
    print(c.split("/")[-1], "frames", n, "still %.0f%%" % (100 * still.mean()), "flicker %.2f" % fl)
    print("  frame :", " ".join("%5d" % f for f in FR if f < n))
    print("  detail:", " ".join("%5.2f" % (lap(Y[f]) / lp) for f in FR if f < n))
    print("  luma  :", " ".join("%+5.1f" % float((Y[f] - yp)[still].mean()) for f in FR if f < n))

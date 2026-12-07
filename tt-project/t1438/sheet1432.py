"""Task 1432 held-trees: fur-window strips around held frames; top row Y, bottom row |Y[t]-Y[t-1]| x 8."""
import sys, numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
x0, y0, w, h = 100, 330, 320, 240
out = sys.argv[1]
rows = []
for spec in sys.argv[2:]:
    name, path, a, b = spec.split("|")
    a, b = int(a), int(b)
    fs = H * W * 3 // 2
    raw = np.memmap(path, np.uint8, "r")

    def Y(t):
        return np.asarray(raw[t * fs : t * fs + H * W]).reshape(H, W)[y0 : y0 + h, x0 : x0 + w].astype(np.int16)

    top, bot = [], []
    for t in range(a, b):
        cur, prev = Y(t), Y(t - 1)
        top.append(np.clip(cur, 0, 255).astype(np.uint8)[::2, ::2])
        bot.append(np.clip(np.abs(cur - prev) * 8, 0, 255).astype(np.uint8)[::2, ::2])
    strip = np.vstack([np.hstack(top), np.hstack(bot)])
    im = Image.fromarray(strip).convert("RGB")
    d = ImageDraw.Draw(im)
    for i, t in enumerate(range(a, b)):
        d.text((i * w // 2 + 3, 2), "%s f%d" % (name if i == 0 else "", t), fill=(255, 255, 0))
        d.text((i * w // 2 + 3, h // 2 + 2), "step %.1f" % float(np.abs(Y(t) - Y(t - 1)).mean()), fill=(0, 255, 0))
    rows.append(np.asarray(im))
Image.fromarray(np.vstack(rows)).save(out, quality=88)

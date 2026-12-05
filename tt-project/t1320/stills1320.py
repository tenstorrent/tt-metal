#!/usr/bin/env python3
"""stills1320.py: task #1320. The stills an AI looks at (RULE-WOBBLE.txt, "who looks"); they move no verdict line.

  stills1320.py frames OUT_PREFIX CLIP T [T ...]      whole frames with the sign-text (red) and leaves (green) windows drawn
  stills1320.py sheet OUT.png T_FIRST N NAME=CLIP ...  per clip two rows of N frames from T_FIRST: the sign-text window
                                                       x2 in colour; under it |frame - frame before| x 8 on the Y plane
CLIP is a lossless .yuv (1344x768 yuv420p) or an .mp4. Colour: BT.601 limited range, as the clips are tagged.
"""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FR = W * H * 3 // 2
WINDOWS = {"text": (1150, 300, 192, (255, 0, 0)), "leaves": (0, 270, 192, (0, 255, 0))}


def load(path):
    if path.endswith(".yuv"):
        return np.memmap(path, np.uint8, "r").reshape(-1, FR)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, FR)


def rgb(frame):
    y = frame[:H * W].reshape(H, W).astype(np.float32)
    u = frame[H * W:H * W * 5 // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    v = frame[H * W * 5 // 4:].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    c = (y - 16) * (255 / 219)
    out = np.stack([c + 1.596 * v, c - 0.392 * u - 0.813 * v, c + 2.017 * u], -1)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def frames(prefix, path, ts):
    clip = load(path)
    for t in ts:
        im = Image.fromarray(rgb(np.asarray(clip[t])))
        dr = ImageDraw.Draw(im)
        for x0, y0, q, col in WINDOWS.values():
            dr.rectangle([x0, y0, x0 + q - 1, y0 + q - 1], outline=col, width=2)
        im.save(f"{prefix}-f{t:03d}.png")
        print(f"{prefix}-f{t:03d}.png")


def sheet(out, t0, n, pairs):
    x0, y0, q, _ = WINDOWS["text"]
    k = 2
    lab = 14
    canvas = Image.new("RGB", (n * q * k, len(pairs) * (2 * q * k + lab)), (0, 0, 0))
    dr = ImageDraw.Draw(canvas)
    for i, pair in enumerate(pairs):
        name, path = pair.split("=", 1)
        clip = load(path)
        top = i * (2 * q * k + lab)
        dr.text((2, top + 1), f"{name}: frames {t0}..{t0 + n - 1} (phase {t0 % 17}..), sign-text window x2; under it |frame - frame before| x8, Y plane",
                fill=(255, 255, 0))
        for j in range(n):
            t = t0 + j
            cur = np.asarray(clip[t])
            col = rgb(cur)[y0:y0 + q, x0:x0 + q]
            ya = cur[:H * W].reshape(H, W)[y0:y0 + q, x0:x0 + q].astype(np.int16)
            yb = np.asarray(clip[t - 1])[:H * W].reshape(H, W)[y0:y0 + q, x0:x0 + q].astype(np.int16)
            dif = np.clip(np.abs(ya - yb) * 8, 0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(col).resize((q * k, q * k), Image.NEAREST), (j * q * k, top + lab))
            canvas.paste(Image.fromarray(dif).resize((q * k, q * k), Image.NEAREST).convert("RGB"), (j * q * k, top + lab + q * k))
            dr.text((j * q * k + 3, top + lab + 2), f"{t} p{t % 17}", fill=(255, 255, 0))
        del clip
    canvas.save(out)
    print(out)


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        frames(sys.argv[2], sys.argv[3], [int(a) for a in sys.argv[4:]])
    elif sys.argv[1] == "sheet":
        sheet(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    else:
        sys.exit(__doc__)

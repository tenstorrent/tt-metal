#!/usr/bin/env python3
"""look2_1442.py OUTDIR FIRST LAST SEED ARM:CLIP... -> two contact sheets per seed for the look (R7):
last-<seed>.jpg  the last frame of each arm beside the last picture (full frame, half size) and the fur window at 2x;
motion-<seed>.jpg the fur window at 2x on the three frames where the served clip's fur moves most (S first)."""
import json, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

out, first, last, seed, specs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
W, H, BOX = 1344, 768, (100, 330, 320, 240)


def frames(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def cover(p):
    img = Image.open(p).convert("RGB")
    s = max(W / img.width, H / img.height)
    nw, nh = max(W, round(img.width * s)), max(H, round(img.height * s))
    x, y = (nw - W) // 2, (nh - H) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))


def lab(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 8 + 7 * len(text), 16), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 0))
    return img


clips = [(s.split(":", 1)[0], frames(s.split(":", 1)[1])) for s in specs]
bx, by, bw, bh = BOX
# last frame beside the last picture
tiles = [lab(cover(last).resize((W // 2, H // 2), Image.LANCZOS), "last picture")]
tiles += [lab(Image.fromarray(f[-1]).resize((W // 2, H // 2), Image.LANCZOS), f"{a} frame {len(f) - 1}") for a, f in clips]
sheet = Image.new("RGB", (W // 2 * len(tiles), H // 2))
for i, t in enumerate(tiles):
    sheet.paste(t, (i * W // 2, 0))
sheet.save(f"{out}/last-{seed}.jpg", quality=90)
# the fur window on the frames where the served clip moves most
g = clips[0][1][:, by:by + bh, bx:bx + bw].astype(np.float32).mean(-1)
step = np.abs(g[1:] - g[:-1]).mean((1, 2))
pick = []
for t in np.argsort(-step):
    t = int(t) + 1
    if 24 <= t <= 236 and all(abs(t - p) > 20 for p in pick):
        pick.append(t)
    if len(pick) == 3:
        break
pick.sort()
sheet = Image.new("RGB", (bw * 2 * len(clips), bh * 2 * len(pick)))
for r, t in enumerate(pick):
    for c, (a, f) in enumerate(clips):
        tile = Image.fromarray(f[t, by:by + bh, bx:bx + bw]).resize((bw * 2, bh * 2), Image.LANCZOS)
        sheet.paste(lab(tile, f"{a} f{t}"), (c * bw * 2, r * bh * 2))
sheet.save(f"{out}/motion-{seed}.jpg", quality=90)
print(json.dumps({"seed": seed, "frames": pick}))

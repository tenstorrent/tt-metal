"""Task 2090: contact sheets of a job's raw frames, one row per clip (frames 0, 17, 120, 242 at 336x192).
Usage: look2090.py <frames dir> <out dir> <prefix>; writes <out dir>/<prefix>-sheet-<n>.png, 14 clips a sheet."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, PICK = 1344, 768, (0, 17, 120, 242)
src, out, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
clips = sorted(src.glob(pre + "-*.yuv"))
fsz = W * H * 3 // 2
import os

PER, TW = int(os.environ.get("PER", 14)), int(os.environ.get("TW", 336))
TH = TW * 192 // 336
clips = [c for c in clips if os.environ.get("ONLY", "") in c.stem]
for n in range(0, len(clips), PER):
    part = clips[n : n + PER]
    sheet = Image.new("RGB", (TW * len(PICK), TH * len(part)))
    for r, c in enumerate(part):
        m = np.memmap(c, dtype=np.uint8, mode="r")
        for k, f in enumerate(PICK):
            if (f + 1) * fsz > m.size:
                continue
            b = np.asarray(m[f * fsz : (f + 1) * fsz])
            y = Image.fromarray(b[: W * H].reshape(H, W), "L")
            u = Image.fromarray(b[W * H : W * H * 5 // 4].reshape(H // 2, W // 2), "L").resize((W, H))
            v = Image.fromarray(b[W * H * 5 // 4 :].reshape(H // 2, W // 2), "L").resize((W, H))
            im = Image.merge("YCbCr", (y, u, v)).convert("RGB").resize((TW, TH))
            sheet.paste(im, (TW * k, TH * r))
        ImageDraw.Draw(sheet).text((4, TH * r + 4), c.stem + "  frames " + ",".join(map(str, PICK)), fill=(255, 255, 0))
    sheet.save(out / f"{pre}-sheet-{n // PER}.png")
    print(out / f"{pre}-sheet-{n // PER}.png", len(part))

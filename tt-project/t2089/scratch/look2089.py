"""Task 2089: contact sheets of a job's raw frames, one row per clip (frames 0, 17, 120, 242 at 336x192).
Usage: look2089.py <frames dir> <out dir> <prefix>; writes <out dir>/<prefix>-sheet-<n>.png, 14 clips a sheet."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, PICK = 1344, 768, (0, 17, 120, 242)
src, out, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
clips = sorted(src.glob(pre + "-*.yuv"))
fsz = W * H * 3 // 2
for n in range(0, len(clips), 14):
    part = clips[n : n + 14]
    sheet = Image.new("RGB", (336 * len(PICK), 192 * len(part)))
    for r, c in enumerate(part):
        m = np.memmap(c, dtype=np.uint8, mode="r")
        for k, f in enumerate(PICK):
            if (f + 1) * fsz > m.size:
                continue
            b = np.asarray(m[f * fsz : (f + 1) * fsz])
            y = Image.fromarray(b[: W * H].reshape(H, W), "L")
            u = Image.fromarray(b[W * H : W * H * 5 // 4].reshape(H // 2, W // 2), "L").resize((W, H))
            v = Image.fromarray(b[W * H * 5 // 4 :].reshape(H // 2, W // 2), "L").resize((W, H))
            im = Image.merge("YCbCr", (y, u, v)).convert("RGB").resize((336, 192))
            sheet.paste(im, (336 * k, 192 * r))
        ImageDraw.Draw(sheet).text((4, 192 * r + 4), c.stem + "  frames " + ",".join(map(str, PICK)), fill=(255, 255, 0))
    sheet.save(out / f"{pre}-sheet-{n // 14}.png")
    print(out / f"{pre}-sheet-{n // 14}.png", len(part))

#!/usr/bin/env python3
"""burst1498.py BASE.yuv ARM.yuv OUT.png [first frame, default 109]      (python -I)
Task 1498, for the eye: the frames where the arm's still-pixel step peaks (pulse row; frame 111).
4 consecutive frames; lines: base frame, base |frame - previous| luma x8, arm frame, arm step x8; 1/3 size.
Lossless frames (yuv420p 1344x768), no model."""
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from look1498 import H, W, font, planes, rgb  # noqa: E402

S = 3


def main(base, arm, out, first=109):
    frames = list(range(first, first + 4))
    w, h, pad = W // S, H // S, 22
    sheet = Image.new("RGB", (w * 4, (h + pad) * 4), "black")
    d = ImageDraw.Draw(sheet)
    for r, (path, label) in enumerate(((base, "base"), (arm, "arm"))):
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for c, i in enumerate(frames):
            y0 = (2 * r) * (h + pad)
            sheet.paste(Image.fromarray(rgb(mm, i)).resize((w, h), Image.LANCZOS), (c * w, y0 + pad))
            d.text((c * w + 4, y0 + 2), "%s frame %d" % (label, i), fill="white", font=font(15))
            step = np.abs(planes(mm, i)[0].astype(np.int16) - planes(mm, i - 1)[0].astype(np.int16))
            y1 = (2 * r + 1) * (h + pad)
            small = step.reshape(h, S, w, S).max(axis=(1, 3))
            sheet.paste(Image.fromarray(np.clip(small * 8, 0, 255).astype(np.uint8)), (c * w, y1 + pad))
            d.text((c * w + 4, y1 + 2), "%s |f%d - f%d| x8  mean %.2f" % (label, i, i - 1, step.mean()),
                   fill="white", font=font(15))
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(a) for a in sys.argv[4:5]))

"""sheet1230.py <out.png> <picture> <frames, comma separated> <last picture|-> <label>=<clip.mp4> ...: a still sheet, CPU only.
One row per clip: the start picture (cover-cropped to 1344x768), then the named frames of the clip as stored in the
file; with a last picture, that picture closes each row. Cells are 448x256. A second file <out>.crop.png holds the same
cells as 1:1 crops of 384x256 around the sign text (x 960..1344, y 268..524) to judge detail."""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def frames(clip, idx):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    return [(min(i, len(a) - 1), Image.fromarray(a[min(i, len(a) - 1)])) for i in idx]


def main():
    out, pic, idx, last = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
    rows = [a.split("=", 1) for a in sys.argv[5:]]
    first = cover(Image.open(pic).convert("RGB"), W, H)
    lastp = cover(Image.open(last).convert("RGB"), W, H) if last != "-" else None
    cols = 1 + len(idx) + (1 if lastp else 0)
    for name, cw, ch, cut in ((out, 448, 256, None), (out[:-4] + ".crop.png", 384, 256, (960, 268, 1344, 524))):
        sheet = Image.new("RGB", (cols * cw, len(rows) * (ch + 18)), "black")
        d = ImageDraw.Draw(sheet)
        for r, (label, clip) in enumerate(rows):
            cells = [("start picture", first)] + [(f"{label} f{i}", im) for i, im in frames(clip, idx)]
            if lastp:
                cells.append(("last picture", lastp))
            for c, (text, im) in enumerate(cells):
                im = im.crop(cut) if cut else im.resize((cw, ch), Image.LANCZOS)
                sheet.paste(im, (c * cw, r * (ch + 18) + 18))
                d.text((c * cw + 4, r * (ch + 18) + 3), text, fill="white")
        sheet.save(name)
        print(name)


if __name__ == "__main__":
    main()

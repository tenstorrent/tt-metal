#!/usr/bin/env python3
"""Contact sheet of clips for the strip look of RULE-BG.txt (task 1361).

  sheet.py OUT.jpg [--pts 0,0.25,0.5,0.75,0.999 | --frames 0,8,24] [--crop X,Y,W,H] LABEL=CLIP ...

One row per clip, one panel per point (share of the clip, the same indices as bgkept.py, or
frame numbers), 336x192 each, the label and the frame number written in the panel.
--crop cuts that window of the 1344x768 frame instead of the whole frame.
numpy + PIL + ffmpeg (signfind.grab).
"""
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signfind import grab, nframes  # noqa: E402

PW, PH = 336, 192


def main(argv):
    out, pts, frames, crop, rows = argv[0], (0, 0.25, 0.5, 0.75, 0.999), None, None, []
    it = iter(argv[1:])
    for a in it:
        if a == "--pts":
            pts = tuple(float(v) for v in next(it).split(","))
        elif a == "--frames":
            frames = [int(v) for v in next(it).split(",")]
        elif a == "--crop":
            crop = tuple(int(v) for v in next(it).split(","))
        else:
            rows.append(a.split("=", 1))
    ncol = len(frames or pts)
    ph = PH if not crop else int(round(PW * crop[3] / crop[2]))
    sheet = Image.new("RGB", (PW * ncol, ph * len(rows)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for r, (label, path) in enumerate(rows):
        try:
            n = nframes(path)
            idx = [min(n - 1, f) for f in frames] if frames else [min(n - 1, int(n * f)) for f in pts]
            for c, (i, rgb) in enumerate(zip(idx, grab(path, idx))):
                im = Image.fromarray(rgb)
                if crop:
                    im = im.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))
                sheet.paste(im.resize((PW, ph), Image.BICUBIC), (c * PW, r * ph))
                d.text((c * PW + 4, r * ph + ph - 12), "f%d" % i, fill=(255, 255, 0))
        except Exception as e:
            d.text((4, r * ph + 30), repr(e)[:120], fill=(255, 60, 60))
        d.rectangle([0, r * ph, 8 + 7 * len(label), r * ph + 13], fill=(0, 0, 0))
        d.text((4, r * ph + 1), label, fill=(255, 255, 255))
    sheet.save(out, quality=82)


if __name__ == "__main__":
    main(sys.argv[1:])

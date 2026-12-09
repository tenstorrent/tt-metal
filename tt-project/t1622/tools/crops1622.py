#!/usr/bin/env python3
"""[t1622 copy of /home/smarton/fasth3/private/sharp-chili/crops.py: env CANVAS=WxH is the size WINDOW is given in and a picture is cover-cropped to; with nothing set it computes what the original does]
crops.py OUT.jpg WINDOW FRAMES LABEL=CLIP...: a sheet of 2x crops (pixel-doubled, no smoothing; env Z sets another zoom), one row per
clip and one column per frame. WINDOW is x,y,w,h in 1344x768 units, FRAMES e.g. 8,24,120. A CLIP that is a
picture (jpg, png) is cover-cropped to 1344x768 and shown once per column. Run with python -I."""
import io
import os
import math
import subprocess
import sys

from PIL import Image, ImageDraw

CW, CH = [int(v) for v in os.environ.get("CANVAS", "1344x768").split("x")]  # t1622


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def frame(clip, f):
    if clip.lower().endswith((".jpg", ".jpeg", ".png")):
        return cover(Image.open(clip).convert("RGB"), CW, CH)
    png = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", f"select=eq(n\\,{f})", "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGB")


def main(out, win, frames, items):
    x, y, w, h = [int(v) for v in win.split(",")]
    frames = [int(v) for v in frames.split(",")]
    z, bar = int(os.environ.get("Z", "2")), 18
    sheet = Image.new("RGB", (len(frames) * w * z, len(items) * (h * z + bar)), "black")
    d = ImageDraw.Draw(sheet)
    for r, it in enumerate(items):
        label, clip = it.split("=", 1)
        for c, f in enumerate(frames):
            im = frame(clip, f)
            sx, sy = im.width / CW, im.height / CH
            cr = im.crop((round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)))
            sheet.paste(cr.resize((w * z, h * z), Image.NEAREST), (c * w * z, r * (h * z + bar) + bar))
            d.text((c * w * z + 4, r * (h * z + bar) + 3), f"{label}  frame {f}", fill="white")
    sheet.save(out, quality=95)
    print(out, sheet.size)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])

#!/usr/bin/env python3
"""t1110: several strips (stills at 0/25/50/75/100%) stacked into one sheet, a text line above each.

    sheet1110.py OUT.png "LABEL=STRIP.png" ...       (python -I; the strips are only read)
"""
import sys

from PIL import Image, ImageDraw

BAR = 18


def main():
    out, pairs = sys.argv[1], [x.split("=", 1) for x in sys.argv[2:]]
    strips = [(label, Image.open(path).convert("RGB")) for label, path in pairs]
    width = max(im.width for _, im in strips)
    sheet = Image.new("RGB", (width, sum(im.height + BAR for _, im in strips)), (0, 0, 0))
    draw, y = ImageDraw.Draw(sheet), 0
    for label, im in strips:
        draw.text((4, y + 3), label + "   | stills at 0 / 25 / 50 / 75 / 100% of the clip", fill=(255, 255, 255))
        sheet.paste(im, (0, y + BAR))
        y += im.height + BAR
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()

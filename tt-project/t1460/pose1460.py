#!/usr/bin/env python3
"""pose1460.py OUT.png: fa-first and fa-last side by side with a 100 px grid and the rule's face windows, to place the
3x crop boxes of the join sheets in each pose. Run with python -I."""
import sys

from PIL import Image, ImageDraw

SRC = "/home/smarton/fasth3/data/t1460/out/srv"
WINS = {"cheek": (740, 405, 170, 160), "mouth": (490, 600, 330, 140), "eyes": (370, 270, 440, 110)}
S = 780 / 1344
sheet = Image.new("RGB", (1560, int(768 * S) + 20), "white")
for i, n in enumerate(("fa-first", "fa-last")):
    im = Image.open(f"{SRC}/{n}.png").convert("RGB")
    if im.size != (1344, 768):
        im = im.resize((1344, 768), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for x in range(100, 1344, 100):
        d.line([(x, 0), (x, 768)], fill=(255, 255, 0), width=1)
        d.text((x + 3, 3), str(x), fill=(255, 255, 0))
    for y in range(100, 768, 100):
        d.line([(0, y), (1344, y)], fill=(255, 255, 0), width=1)
        d.text((3, y + 3), str(y), fill=(255, 255, 0))
    for k, (x, y, w, h) in WINS.items():
        d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=2)
    sheet.paste(im.resize((780, int(768 * S)), Image.LANCZOS), (i * 780, 20))
    ImageDraw.Draw(sheet).text((i * 780 + 5, 4), n, fill="black")
sheet.save(sys.argv[1])

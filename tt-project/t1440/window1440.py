"""Draw the subject windows (picked by eye from frame 8 of the 11-27 clips alone) for a check (task #1440).

windows.json: {"f243-s0": [x, y, 320, 240], ...} in 1344x768 pixels. 320x240 is the size of the hedgehog
window of the earlier tasks; each window holds the fox's head and chest in frame 8 of the 11-27 clip.
"""
import json
import sys

from PIL import Image, ImageDraw

W, H = 1344, 768
root, wins = sys.argv[1], json.load(open(sys.argv[2]))
for length in (243, 158):
    sheet = Image.new("RGB", (W // 2 * 5, H // 2))
    crops = Image.new("RGB", (320 * 5, 240))
    for seed in range(5):
        im = Image.open(f"{root}/f{length}-s{seed}-n8.png").convert("RGB")
        x, y, w, h = wins[f"f{length}-s{seed}"]
        assert x % 2 == 0 and y % 2 == 0 and 16 <= x and x + w <= W - 16 and 16 <= y and y + h <= H - 16
        crops.paste(im.crop((x, y, x + w, y + h)), (seed * 320, 0))
        ImageDraw.Draw(im).rectangle((x, y, x + w, y + h), outline=(255, 0, 255), width=4)
        sheet.paste(im.resize((W // 2, H // 2)), (seed * W // 2, 0))
    sheet.save(f"{root}/windows-f{length}.png")
    crops.save(f"{root}/windowcrops-f{length}.png")

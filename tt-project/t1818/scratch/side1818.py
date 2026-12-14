"""Side-by-side look sheet: arm (a) of task 1810 | arm e | arm w, per seed and frame."""
import sys
from PIL import Image, ImageDraw

carry, arm_a, out = sys.argv[1:4]
seeds = [int(s) for s in sys.argv[4].split(",")]
frames = [int(f) for f in sys.argv[5].split(",")]
W = 640
cols = [("a", arm_a), ("e", carry + "/e"), ("w", carry + "/w")]
tiles = []
for s in seeds:
    for f in frames:
        row = []
        for name, root in cols:
            im = Image.open(f"{root}/s{s}/look-f{f:03d}.jpg").convert("RGB")
            im = im.resize((W, round(im.height * W / im.width)))
            ImageDraw.Draw(im).text((6, 6), f"{name} s{s} f{f}", fill=(255, 255, 0))
            row.append(im)
        tiles.append(row)
h = tiles[0][0].height
sheet = Image.new("RGB", (W * len(cols), h * len(tiles)))
for r, row in enumerate(tiles):
    for c, im in enumerate(row):
        sheet.paste(im, (c * W, r * h))
sheet.save(out, quality=88)
print(out, sheet.size)

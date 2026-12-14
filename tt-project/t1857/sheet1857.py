# t1857: scene B's reference sheet (old-town street of task 1070's fixture) in the form of tt-project/t1789/sheet1789.py:
# the same ginger cat panels, the red postbox with the bicycles and the street setting cut from the start picture.
# Made by mk in tt-project/t1857 from sheet1789.py; the character (a ginger tabby cat) is in neither the start nor the last picture.
# Sources, FastH3's own renders only: the cat from task 1762's clip (frames 0, 30, ..., 240 as jpg), the hose reel and
# the setting from task 1524's own render of the garden centre (its frame 0 as png). Form: the ex4 sheet of task 1786's
# job (1344x768, black bars x 0..143 and 1215..1343, rows y 0..285 / 289..485 / 489..767, grey panels).
# Use: python sheet1789.py <cat frame dir> <garden frame png> <out png>
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

CAT, GARDEN, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
BOX = (540, 560, 740, 710)  # the cat with a margin, in the 1344x768 frame
GREY = (210, 210, 210)
X0, X1 = 144, 1215  # content columns


def cat_cut(i, box=BOX):
    """The cat of frame i as it stands on its doorstep, with the blue door behind it replaced by the panel grey
    (blue by hue; the cat and the stone step are left as they are)."""
    im = Image.open(CAT / f"f{i:02d}.jpg").convert("RGB").crop(box)
    hsv = np.asarray(im.convert("HSV")).astype(np.float32)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    door = (h > 185) & (h < 265) & (s > 0.18)
    d = Image.fromarray((door * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.MaxFilter(5))
    m = Image.fromarray(255 - np.asarray(d.filter(ImageFilter.GaussianBlur(0.8))))
    return im, m


def cat_panel(i, w, h, zoom, focus=(0.5, 0.52), box=BOX):
    im, m = cat_cut(i, box)
    size = (round(im.width * zoom), round(im.height * zoom))
    im, m = im.resize(size, Image.LANCZOS), m.resize(size, Image.BILINEAR)
    panel = Image.new("RGB", (w, h), GREY)
    ox, oy = round(w / 2 - focus[0] * size[0]), round(h / 2 - focus[1] * size[1])
    panel.paste(im, (ox, oy), m)
    return panel


sheet = Image.new("RGB", (1344, 768), (0, 0, 0))
# top row: two big views and a grid of six poses
cols = [(144, 500), (503, 858), (861, 1215)]
sheet.paste(cat_panel(1, 356, 286, 2.5), (cols[0][0], 0))
sheet.paste(cat_panel(8, 355, 286, 2.5), (cols[1][0], 0))
for k, i in enumerate((2, 3, 4, 5, 7, 9)):
    sheet.paste(cat_panel(i, 117, 142, 1.05), (861 + (k % 3) * 118, (k // 3) * 143))
# middle row: head close-ups, the hose reel of the scene, one more full view
head = (615, 575, 695, 640)
sheet.paste(cat_panel(8, 245, 197, 3.0, focus=(0.5, 0.5), box=head), (144, 289))
sheet.paste(cat_panel(3, 175, 197, 2.6, focus=(0.5, 0.5), box=(625, 575, 705, 645)), (391, 289))
garden = Image.open(GARDEN).convert("RGB")
reel = garden.crop((690, 400, 1120, 700))
reel = reel.resize((round(reel.width * 197 / reel.height), 197), Image.LANCZOS)
mid = Image.new("RGB", (400, 197), (150, 142, 128))
mid.paste(reel, ((400 - reel.width) // 2, 0))
sheet.paste(mid, (569, 289))
sheet.paste(cat_panel(6, 244, 197, 1.75), (971, 289))
# bottom row: the setting (the sign wall of the garden centre, no character in it), letterboxed
setting = garden.crop((0, 250, 1344, 516)).resize((1071, 212), Image.LANCZOS)  # the street's ground floors, nobody in it
sheet.paste(setting, (144, 489 + (279 - 212) // 2))
sheet.save(OUT)
print(OUT, sheet.size)

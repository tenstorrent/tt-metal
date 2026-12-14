# sheet1808.py <1789 sheet.png> <out marked.png>: the marked sheet of t1808 (RULE.txt, marks M1 and M2).
# The cat panels of task 1789's sheet (tt-project/t1789/sheet1789.py: top row y 0..286, middle row cat panels
# x 144..566 and x 971..1215 at y 289..486) get a blue coat: every ginger fur pixel (hue 8..52 degrees, sat > 0.38,
# value > 0.25: 1789's fur test) is turned to hue 220 degrees with its saturation and value kept. The white paws, the
# hose reel panel (x 569..969) and the setting row (y >= 500) are not touched. Prints the pixel counts.
import sys

import numpy as np
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
assert im.size == (1344, 768), im.size
hsv = np.asarray(im.convert("HSV")).astype(np.float32)  # H 0..255 (360 degrees), S, V 0..255
h, s, v = hsv[..., 0] * 360.0 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
fur = (h >= 8) & (h <= 52) & (s > 0.38) & (v > 0.25)
panel = np.zeros(fur.shape, bool)
panel[0:287, :] = True
panel[287:500, 144:567] = True
panel[287:500, 971:1216] = True
m = fur & panel
new = hsv.copy()
new[..., 0][m] = 220.0 * 255.0 / 360.0
marked = Image.fromarray(new.astype(np.uint8), "HSV").convert("RGB")
marked.save(out)
hsv2 = np.asarray(marked.convert("HSV")).astype(np.float32)
h2, s2, v2 = hsv2[..., 0] * 360.0 / 255.0, hsv2[..., 1] / 255.0, hsv2[..., 2] / 255.0
blue = (h2 >= 190) & (h2 <= 260) & (s2 > 0.38) & (v2 > 0.25)
print(
    {
        "ginger_in_cat_panels": int(m.sum()),
        "ginger_left_elsewhere": int((fur & ~panel).sum()),
        "blue_before": int(((h >= 190) & (h <= 260) & (s > 0.38) & (v > 0.25)).sum()),
        "blue_after": int(blue.sum()),
        "blue_share_after": round(float(blue.mean()), 4),
    }
)

"""look1243.py <forwards> <value-0 clip.mp4> <value-1 clip.mp4> <out dir> <rows dir>: what a reader looks at, CPU only.
For one same-noise pair (MINIMAX_H3_DYNAMIC_LENGTH=0 left or on top, =1 right or below):
  <out>/f<N>-sign-stills.png   the sign region (x 960..1344, y 268..524, 1:1 x2) at frames 24, 60, 120, 180, 240: row 1 the value 0,
                               row 2 the value 1, rows 3 and 4 the change from the frame before (absolute, times 8) of each
  <out>/f<N>-sign-strip.png    pixel rows through the three text lines (y 343, 393, 458; x 1150..1342) of every frame, stacked top to bottom
                               (time runs down, x3): steady text gives straight vertical lines, a wobble bends or breaks them
  <out>/f<N>-diff-mean.png     the mean over frames 24..last of the change from the frame before (times 16), whole frame,
                               value 0 left, value 1 right: where each clip flickers
  <rows>/look-f<N>.json        first.py's sign-text figure by quarter of the clip, and how far the two arms' frames differ
No verdict is written here."""
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
f, c0, c1, out, rows = sys.argv[1:6]


def gray(c):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", c, "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def rgb_at(c, idx):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", c, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


y = {"dl0": gray(c0), "dl1": gray(c1)}
n = min(len(y["dl0"]), len(y["dl1"]))
idx = [i for i in (24, 60, 120, 180, 240) if i < n]
X0, Y0, X1, Y1 = 960, 268, 1344, 524
cw, ch = (X1 - X0) * 2, (Y1 - Y0) * 2
sheet = Image.new("RGB", (len(idx) * cw, 4 * (ch + 18)), "black")
d = ImageDraw.Draw(sheet)
for r, lab in enumerate(("dl0", "dl1")):
    col = rgb_at(c0 if lab == "dl0" else c1, idx)
    for k, i in enumerate(idx):
        im = Image.fromarray(col[k][Y0:Y1, X0:X1]).resize((cw, ch), Image.NEAREST)
        sheet.paste(im, (k * cw, r * (ch + 18) + 18))
        d.text((k * cw + 4, r * (ch + 18) + 3), f"value {lab[-1]}, frame {i}", fill="white")
        df = np.clip(np.abs(y[lab][i].astype(np.int16) - y[lab][i - 1].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        im = Image.fromarray(df[Y0:Y1, X0:X1]).resize((cw, ch), Image.NEAREST).convert("RGB")
        sheet.paste(im, (k * cw, (2 + r) * (ch + 18) + 18))
        d.text((k * cw + 4, (2 + r) * (ch + 18) + 3), f"value {lab[-1]}, |frame {i} - frame {i - 1}| x8", fill="white")
sheet.save(f"{out}/f{f}-sign-stills.png")
strips = []
for lab in ("dl0", "dl1"):
    for yy in (343, 393, 458):
        s = y[lab][:n, yy, 1150:1342]
        strips.append((f"value {lab[-1]}, y {yy}", Image.fromarray(s).resize((192 * 3, n * 3), Image.NEAREST)))
strip = Image.new("RGB", (len(strips) * (192 * 3 + 8), n * 3 + 18), "black")
d = ImageDraw.Draw(strip)
for k, (t, im) in enumerate(strips):
    strip.paste(im.convert("RGB"), (k * (192 * 3 + 8), 18))
    d.text((k * (192 * 3 + 8) + 4, 3), t, fill="white")
strip.save(f"{out}/f{f}-sign-strip.png")
means = []
for lab in ("dl0", "dl1"):
    acc = np.zeros((H, W), np.float64)
    for i in range(25, n):
        acc += np.abs(y[lab][i].astype(np.int16) - y[lab][i - 1].astype(np.int16))
    means.append(np.clip(acc / (n - 25) * 16, 0, 255).astype(np.uint8))
both = Image.fromarray(np.concatenate(means, 1)).convert("RGB")
d = ImageDraw.Draw(both)
d.text((6, 6), "value 0: mean |frame - frame before| x16, frames 24..last", fill="yellow")
d.text((W + 6, 6), "value 1", fill="yellow")
for k in (0, 1):
    d.rectangle((k * W + 1150, 300, k * W + 1342, 492), outline="red")
    d.rectangle((k * W + 0, 270, k * W + 192, 462), outline="red")
both.save(f"{out}/f{f}-diff-mean.png")
spans = [(24, 78), (78, 133), (133, 188), (188, n)]
by = {}
for lab in ("dl0", "dl1"):
    v = []
    for a, b in spans:
        win = y[lab][a:b, 300:492, 1150:1342].astype(np.float32)
        dd = win[1:] - win[:-1]
        dd = dd - dd.mean((1, 2), keepdims=True)
        v.append(round(float(np.abs(dd).mean()), 2))
    by[lab] = v
adm = [float(np.abs(y["dl0"][i].astype(np.int16) - y["dl1"][i].astype(np.int16)).mean()) for i in range(n)]
ads = [float(np.abs(y["dl0"][i, 300:492, 1150:1342].astype(np.int16) - y["dl1"][i, 300:492, 1150:1342].astype(np.int16)).mean()) for i in range(n)]
res = {"forwards": int(f), "frames": n, "spans": [f"{a}-{b - 1}" for a, b in spans], "text_by_span": by, "arm_diff_mean": round(sum(adm) / n, 2),
       "arm_diff_sign": round(sum(ads) / n, 2), "arm_diff_frames": {str(i): round(adm[i], 2) for i in (0, 8, 24, 120, 240) if i < n}}
json.dump(res, open(f"{rows}/look-f{f}.json", "w"))
print(json.dumps(res))

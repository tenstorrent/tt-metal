"""Task 1495: interim read of pass 1 (896x512, decoded as it is), frames 0-24. Addendum 18 of RULE.txt:
windows are the 1344x768 windows times 2/3; a D read here is in small-clip pixels and times 1.5. No verdict.
usage: interim1495.py <frames dir> <out prefix>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HEAD = (160, 219, 149, 139)  # (240, 328, 224, 208) x 2/3
SIGN = (767, 200, 128)  # (1150, 300, 192) x 2/3
FUR = (67, 220, 213, 160)  # (100, 330, 320, 240) x 2/3
S = 16  # +-24 px x 2/3


def luma(rgb):
    a = np.asarray(rgb, np.float32)
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def shift(a0, yt):
    x0, y0, w, h = HEAD
    best = None
    for dy in range(-S, S + 1):
        for dx in range(-S, S + 1):
            m = float(np.mean((yt[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2], best[0][0]


def main(src, out):
    fr = [Image.open(Path(src) / f"{i:04d}.png").convert("RGB") for i in range(25)]
    ys = [luma(f) for f in fr]
    x0, y0, w, h = HEAD
    a0 = ys[0][y0:y0 + h, x0:x0 + w]
    rows = {"size": list(fr[0].size), "head": {}, "sign": {}, "luma": {}}
    for t in range(1, 25):
        dx, dy, m = shift(a0, ys[t])
        rows["head"][t] = {"dx": dx, "dy": dy, "rms": round(m ** 0.5, 2)}
    d = max([0] + [rows["head"][t]["dy"] for t in range(1, 9)])
    rows["D_small_px"], rows["D_x1.5"] = d, round(d * 1.5, 1)
    sx, sy, sw = SIGN
    s0 = ys[0][sy:sy + sw, sx:sx + sw]
    for t in (8, 12, 24):
        st = ys[t][sy:sy + sw, sx:sx + sw]
        dd = st - s0
        rows["sign"][t] = {"mean_abs_diff": round(float(np.abs(dd - dd.mean()).mean()), 2),
                           "pcc": round(float(np.corrcoef(s0.ravel(), st.ravel())[0, 1]), 4)}
    steps = [float(np.abs((ys[t + 1] - ys[t])[sy:sy + sw, sx:sx + sw]
                          - (ys[t + 1] - ys[t])[sy:sy + sw, sx:sx + sw].mean()).mean()) for t in range(24)]
    rows["sign_step_0_24"] = [round(v, 2) for v in steps]
    for t in (0, 8, 12, 24):
        rows["luma"][t] = round(float(ys[t].mean()), 2)
    Path(out + ".json").write_text(json.dumps(rows, indent=1))
    # sheet: head crops of frames 0-8 with a fixed line, sign window x2 at 0, 12, 24, whole frames at half size
    m = 24
    cw, ch = w + 2 * m, h + 2 * m
    sheet = Image.new("RGB", (9 * cw, ch + 16 + 256 + 16), "black")
    dr = ImageDraw.Draw(sheet)
    for t in range(9):
        c = fr[t].crop((x0 - m, y0 - m, x0 + w + m, y0 + h + m))
        sheet.paste(c, (t * cw, 16))
        dr.line([(t * cw, 16 + m + 40), (t * cw + cw - 1, 16 + m + 40)], fill=(255, 255, 0))
        dr.text((t * cw + 3, 2), f"f{t} dy={rows['head'][t]['dy'] if t else 0}", fill="white")
    yb = ch + 32
    x = 0
    for t in (0, 12, 24):
        c = fr[t].crop((sx, sy, sx + sw, sy + sw)).resize((256, 256), Image.LANCZOS)
        sheet.paste(c, (x, yb))
        dr.text((x + 3, yb - 14), f"sign f{t} x2", fill="white")
        x += 258
    for t in (0, 12, 24):
        c = fr[t].resize((448, 256), Image.LANCZOS)
        sheet.paste(c, (x, yb))
        dr.text((x + 3, yb - 14), f"whole f{t}", fill="white")
        x += 450
    sheet.save(out + ".jpg", quality=90)
    print(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

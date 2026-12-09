"""eye1603.py <clips root> <ON label> <OFF label> <tok> <out dir>      Task 1603, CPU only.
Stills for the by-eye read of one ON/OFF pair (rule line 9), from the lossless yuv (BT.601 limited range, bilinear
chroma). OFF is always first (left, or top where said), ON second.
  sheet-<tok>-A.jpg, -B.jpg  half-size frames 0, 8, 24 (A) and 120, the middle, the last (B): OFF | ON a row
  full-<tok>-f<i>.jpg        full-size OFF | ON (landscape: OFF over ON) at frame 120 and at two thirds of the clip
  spike-<tok>.jpg            half-size frames k, k+1 of OFF and of ON, k = the largest luma frame step of ON after frame 1
  diff-<tok>.jpg             x8 |frame i+1 - frame i| of luma, OFF | ON, at frames 24, 120 and the middle (shimmer)
  eye-<tok>.json             the luma frame steps of both arms (mean abs, quarter size) and the frames used
"""
import json, re, sys
import numpy as np
from PIL import Image

root, on, off, tok, out = sys.argv[1:6]
m = re.search(r"-z(\d+)x(\d+)-", "-" + tok)
w, h = (int(m.group(1)), int(m.group(2))) if m else (1344, 768)
n = int(re.search(r"-n(\d+)-", "-" + tok).group(1))
mm = {a: np.memmap(f"{root}/{l}/frames/{l}-{tok}.yuv", dtype=np.uint8, mode="r").reshape(n, w * h * 3 // 2) for a, l in (("off", off), ("on", on))}


def luma(a, i):
    return np.asarray(mm[a][i, : w * h]).reshape(h, w)


def rgb(a, i):
    f = np.asarray(mm[a][i])
    u = Image.fromarray(f[w * h : w * h * 5 // 4].reshape(h // 2, w // 2)).resize((w, h), Image.BILINEAR)
    v = Image.fromarray(f[w * h * 5 // 4 :].reshape(h // 2, w // 2)).resize((w, h), Image.BILINEAR)
    Y = (f[: w * h].reshape(h, w).astype(np.float32) - 16) * (255 / 219)
    U = (np.asarray(u, dtype=np.float32) - 128) * (255 / 224)
    V = (np.asarray(v, dtype=np.float32) - 128) * (255 / 224)
    return Image.fromarray(np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], -1) + 0.5, 0, 255).astype(np.uint8))


def grid(rows, name, stack=False, q=88):
    """rows: lists of images; a row's images side by side (stack: one above the other, rows then side by side)."""
    g = 8
    if stack:
        cw = max(i.width for r in rows for i in r)
        ch = sum(i.height for i in rows[0]) + g * (len(rows[0]) - 1)
        im = Image.new("RGB", (len(rows) * cw + g * (len(rows) - 1), ch), (255, 0, 255))
        for c, r in enumerate(rows):
            y = 0
            for i in r:
                im.paste(i, (c * (cw + g), y)); y += i.height + g
    else:
        rw = sum(i.width for i in rows[0]) + g * (len(rows[0]) - 1)
        rh = max(i.height for r in rows for i in r)
        im = Image.new("RGB", (rw, len(rows) * rh + g * (len(rows) - 1)), (255, 0, 255))
        for r_, r in enumerate(rows):
            x = 0
            for i in r:
                im.paste(i, (x, r_ * (rh + g))); x += i.width + g
    im.save(f"{out}/{name}", quality=q)


def half(im):
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)


steps = {a: [float(np.abs(luma(a, i + 1)[::4, ::4].astype(np.int16) - luma(a, i)[::4, ::4]).mean()) for i in range(n - 1)] for a in mm}
k = 2 + int(np.argmax(steps["on"][2:]))
mid = n // 2
A, B = (0, 8, 24), (120, mid, n - 1)
grid([[half(rgb("off", i)), half(rgb("on", i))] for i in A], f"sheet-{tok}-A.jpg")
grid([[half(rgb("off", i)), half(rgb("on", i))] for i in B], f"sheet-{tok}-B.jpg")
full = (120, 2 * n // 3)
for i in full:
    grid([[rgb("off", i), rgb("on", i)]], f"full-{tok}-f{i}.jpg", stack=w > h, q=92)
grid([[half(rgb("off", k)), half(rgb("off", k + 1))], [half(rgb("on", k)), half(rgb("on", k + 1))]], f"spike-{tok}.jpg")
D = (24, 120, mid)
dif = lambda a, i: Image.fromarray(np.clip(np.abs(luma(a, i + 1).astype(np.int16) - luma(a, i)) * 8, 0, 255).astype(np.uint8)).convert("RGB")
grid([[half(dif("off", i)), half(dif("on", i))] for i in D], f"diff-{tok}.jpg")
med = {a: float(np.median(steps[a])) for a in steps}
json.dump({"tok": tok, "w": w, "h": h, "n": n, "sheet_A": A, "sheet_B": B, "full": full, "spike_on_k": k, "diff": D, "step_median": med,
           "step_max_over_median": {a: max(steps[a][1:]) / med[a] for a in steps}, "steps": steps}, open(f"{out}/eye-{tok}.json", "w"))
print(f"eye {tok}: {w}x{h} {n} frames, ON's largest step at frame {k} ({steps['on'][k]:.2f}, median {med['on']:.2f}; OFF there {steps['off'][k]:.2f}, median {med['off']:.2f})")

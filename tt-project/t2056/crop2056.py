#!/usr/bin/env python3
"""Task 2056: 2x crops of one same-noise pair for the look (PASSLINE.md line 10), from task 2054's crop2054.py.

    fasth3-cpu python crop2056.py <model> <seed>  -> <priv>/crop-s<seed>-f<frame>-<subject|bg>.png, <read>/crop-s<seed>.json

Two windows (336x192) of the srv clip, the same at every frame: `subject` = the most Laplacian energy at frame 8;
`bg` = still background: the centre of the background reader's own box of that pair (<read>/bg.jsonl, row key
crop) when it is there, else the least change from frame 8 to 24 among the textured windows. Shown at 2x (nearest,
the clip's own pixels): [start picture at frames 8 and 24 |] srv (left) | ov32 (right), frames 8, 24, 120."""
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import lib2056 as L

CW, CH, STRIDE = 336, 192, 48
FRAMES = (8, 24, 120)


def windows(g, g2):
    lap = np.pad(np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]), 1)
    c = np.pad(lap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    m = np.pad(np.abs(g2 - g).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = lambda t, x, y: float(t[y + CH, x + CW] - t[y, x + CW] - t[y + CH, x] + t[y, x])
    cand = [(box(c, x, y), box(m, x, y), x, y) for y in range(0, L.H - CH + 1, STRIDE) for x in range(0, L.W - CW + 1, STRIDE)]
    sx, sy = max(cand)[2:]
    med = float(np.median([e for e, *_ in cand]))
    still = [(mv, x, y) for e, mv, x, y in cand if e >= med and (abs(x - sx) >= CW or abs(y - sy) >= CH)]
    return {"subject": (sx, sy), "bg": min(still)[1:]}


def panel(im, box, text, font):
    p = im.crop(box).resize((2 * CW, 2 * CH), Image.NEAREST)
    d = ImageDraw.Draw(p)
    d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 26), fill=(0, 0, 0))
    d.text((6, 3), text, fill=(255, 255, 255), font=font)
    return np.asarray(p)


def main():
    import h3_clip_measures as m

    model, seed = L.args()
    raw = {arm: L.yuv(L.clip(model, arm, seed)) for arm in L.ARMS}
    n = min(len(raw[a]) for a in L.ARMS)
    ya = L.luma(raw["srv"])
    wins = windows(ya[min(8, n - 1)].astype(np.float32), ya[min(24, n - 1)].astype(np.float32))
    src = "least change from frame 8 to 24 among the textured windows"
    bg = L.read_dir(model) / "bg.jsonl"
    if bg.exists():
        for l in open(bg):
            row = json.loads(l) if l.strip() else {}
            if row.get("label") == "s%s" % seed and row.get("crop"):
                x, y, cw, ch = row["crop"]
                wins["bg"] = (min(max(0, x + (cw - CW) // 2), L.W - CW), min(max(0, y + (ch - CH) // 2), L.H - CH))
                src = "the centre of the background reader's box %s" % row["crop"]
    pic = m.cover(Image.open(L.start_picture(model)).convert("RGB"), L.W, L.H)
    font = ImageFont.truetype(L.FONT, 18)
    files = []
    for fr in (f for f in FRAMES if f < n):
        ims = {arm: Image.fromarray(L.rgb(raw[arm][fr])) for arm in L.ARMS}
        for k, (x, y) in wins.items():
            box = (x, y, x + CW, y + CH)
            ps = [panel(pic, box, "start picture", font)] if fr <= 24 else []
            ps += [panel(ims[arm], box, "%s  s%s frame %d" % (L.LABEL[arm], seed, fr), font) for arm in L.ARMS]
            png = L.priv_dir(model) / ("crop-s%s-f%d-%s.png" % (seed, fr, k))
            Image.fromarray(np.concatenate(ps, axis=1)).save(png)
            files.append(str(png))
    L.save(
        L.read_dir(model) / ("crop-s%s.json" % seed),
        {"files": files, "windows": {k: [int(x), int(y), CW, CH] for k, (x, y) in wins.items()}, "bg_from": src},
    )
    print("crop %s s%s: %d files, windows %s (bg: %s)" % (model, seed, len(files), wins, src))


if __name__ == "__main__":
    main()

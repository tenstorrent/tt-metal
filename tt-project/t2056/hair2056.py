#!/usr/bin/env python3
"""Task 2056: 2x crop pairs of the hair region for the look that follows a miss of PASSLINE.md line 4 (the
coordinator's update of 12-17 00:38 PST: frames 0 and 8, seeds 42-44, overlap 64 left, overlap 32 right, labelled).

    fasth3-cpu python hair2056.py <model> <seed> [x,y] [name=x,y ...]  -> <priv>/hair-s<seed>-f<frame>.png, <read>/hair-s<seed>.json
                                                           and <priv>/hair-find-s<seed>.jpg (frame 0 at half size
                                                           with the windows drawn)

One window (336x192) of the clip, the same in both arms and at both frames, shown at 2x (nearest, the clip's own
pixels). With no x,y: the window of the srv clip's frame 0 with the most fine detail (sum of |Laplacian|), which is
the hair when the subject's hair is the finest texture of the picture: the find picture shows it (white) beside the
window where overlap 32 loses the most fine detail against 64 at frame 0 (red, `loss`), which is written as a second
pair hair-s<seed>-f<frame>-loss.png. A further window `name=x,y` is drawn yellow and written as
hair-s<seed>-f<frame>-<name>.png. The json carries the fine detail of each window per arm and frame."""
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import lib2056 as L

CW, CH, STRIDE = 336, 192, 48
FRAMES = (0, 8)


def lap(g):
    return np.pad(np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]), 1)


def sums(t):
    c = np.pad(t.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return {
        (x, y): float(c[y + CH, x + CW] - c[y, x + CW] - c[y + CH, x] + c[y, x])
        for y in range(0, L.H - CH + 1, STRIDE)
        for x in range(0, L.W - CW + 1, STRIDE)
    }


def panel(im, box, text, font):
    p = im.crop(box).resize((2 * CW, 2 * CH), Image.NEAREST)
    d = ImageDraw.Draw(p)
    d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 26), fill=(0, 0, 0))
    d.text((6, 3), text, fill=(255, 255, 255), font=font)
    return np.asarray(p)


def main():
    given = {}
    while len(sys.argv) > 3:  # name=x,y (a bare x,y is the window `hair`)
        a = sys.argv.pop(3)
        k, v = a.split("=") if "=" in a else ("hair", a)
        given[k] = tuple(int(i) for i in v.split(","))
    win = given.get("hair")
    model, seed = L.args()
    raw = {arm: L.yuv(L.clip(model, arm, seed)) for arm in L.ARMS}
    n = min(len(raw[a]) for a in L.ARMS)
    if n <= max(FRAMES):
        raise SystemExit("hair %s s%s: a clip has %d frames, under %d" % (model, seed, n, max(FRAMES) + 1))
    y = {arm: L.luma(raw[arm]) for arm in L.ARMS}
    fine = {arm: {f: lap(y[arm][f].astype(np.float32)) for f in FRAMES} for arm in L.ARMS}
    s64, s32 = sums(fine["srv"][0]), sums(fine["ov32"][0])
    wins = {"hair": win or max(s64, key=s64.get), "loss": max(s64, key=lambda k: s64[k] - s32[k])}
    wins.update({k: v for k, v in given.items() if k != "hair"})
    font = ImageFont.truetype(L.FONT, 18)
    files, rows = [], {}
    for k, (x, yy) in wins.items():
        box = (x, yy, x + CW, yy + CH)
        for f in FRAMES:
            ims = {arm: Image.fromarray(L.rgb(raw[arm][f])) for arm in L.ARMS}
            ps = [panel(ims[arm], box, "%s  s%s frame %d" % (L.LABEL[arm], seed, f), font) for arm in L.ARMS]
            png = L.priv_dir(model) / ("hair-s%s-f%d%s.png" % (seed, f, "" if k == "hair" else "-" + k))
            Image.fromarray(np.concatenate(ps, axis=1)).save(png)
            files.append(str(png))
            e = {arm: float(fine[arm][f][yy : yy + CH, x : x + CW].mean()) for arm in L.ARMS}
            rows["%s f%d" % (k, f)] = {"srv": L.r(e["srv"], 4), "ov32": L.r(e["ov32"], 4), "ratio": L.r(e["ov32"] / e["srv"], 4)}
    find = Image.fromarray(L.rgb(raw["srv"][0]))
    d = ImageDraw.Draw(find)
    for k, (x, yy) in sorted(wins.items(), key=lambda kv: kv[0] == "hair"):
        col = (255, 255, 255) if k == "hair" else (255, 0, 0) if k == "loss" else (255, 255, 0)
        d.rectangle((x, yy, x + CW - 1, yy + CH - 1), outline=col, width=4)
    jpg = L.priv_dir(model) / ("hair-find-s%s.jpg" % seed)
    find.resize((L.W // 2, L.H // 2), Image.BILINEAR).save(jpg, quality=85)
    L.save(
        L.read_dir(model) / ("hair-s%s.json" % seed),
        {"files": files, "find": str(jpg), "windows": {k: [int(x), int(yy), CW, CH] for k, (x, yy) in wins.items()},
         "window_from": "given" if win else "most fine detail at frame 0 of the srv clip", "fine_detail_mean_abs_laplacian": rows},
    )
    print("hair %s s%s: windows %s, %s" % (model, seed, wins, rows))


if __name__ == "__main__":
    main()

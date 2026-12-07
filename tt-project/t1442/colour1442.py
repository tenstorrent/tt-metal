#!/usr/bin/env python3
"""colour1442.py PICTURE OUT.jsonl ARM:SEED:CLIP... -> one JSON line per clip (addendum A6 of eros-adapters, 12-07 11:05 PST).

Colour: mean saturation over the frame minus a 16 px border, HSV S = (max - min) / max per pixel on full-range RGB
(sat), and beside it the mean chroma length sqrt(Cb^2 + Cr^2) in 8-bit levels (chroma), which dark pixels do not
inflate. Frames 0, 2, 4, 8, 24, 48, 120, and the start picture cover-cropped to the clip's size.
Grain: the fur window (x 100, y 330, 320 x 240) in grey, every frame. fine = RMS of the frame minus its 5x5 box blur
(strands and grain); step = mean |blur5(Y[t]) - blur5(Y[t-1])| (how much the fur moves, in grey levels);
jump = RMS of the second difference in time of the fine detail / sqrt(6) (grey levels the fine detail is redrawn by
per frame); share = jump / fine (0 = the texture is carried along, 1 = every frame draws new texture).
Per frame arrays are kept, so the table can pick the moving frames with one threshold for all arms of a seed.
"""
import json, math, subprocess, sys
import numpy as np
from PIL import Image

M = 16
FR = (0, 2, 4, 8, 24, 48, 120)
BOX = (100, 330, 320, 240)


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def box5(a):
    c = np.cumsum(np.cumsum(np.pad(a, ((3, 2), (3, 2)), mode="edge"), 0), 1)
    return (c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5]) / 25.0


def colour(rgb):
    a = rgb[M:-M, M:-M].astype(np.float32)
    mx, mn = a.max(-1), a.min(-1)
    sat = float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0).mean())
    cb = -0.168736 * a[..., 0] - 0.331264 * a[..., 1] + 0.5 * a[..., 2]
    cr = 0.5 * a[..., 0] - 0.418688 * a[..., 1] - 0.081312 * a[..., 2]
    return sat, float(np.sqrt(cb * cb + cr * cr).mean())


def size(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return [int(x) for x in p.stdout.strip().split(",")[:2]]


def main():
    pic, out, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
    with open(out, "a") as fo:
        for spec in specs:
            arm, seed, path = spec.split(":", 2)
            w, h = size(path)
            sel = "+".join(f"eq(n\\,{f})" for f in FR)
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{sel}'", "-vsync", "0",
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
            fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
            psat, pchr = colour(np.asarray(cover(Image.open(pic).convert("RGB"), w, h)))
            rec = {"arm": arm, "seed": int(seed), "clip": path.split("/")[-1], "pic_sat": psat, "pic_chroma": pchr,
                   "sat": {}, "chroma": {}}
            for f, a in zip(FR, fr):
                rec["sat"][str(f)], rec["chroma"][str(f)] = colour(a)
            bx, by, bw, bh = BOX
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"extractplanes=y,crop={bw}:{bh}:{bx}:{by}",
                                  "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
            Y = np.frombuffer(raw, np.uint8).reshape(-1, bh, bw).astype(np.float32)
            n = len(Y)
            lo = [box5(y) for y in Y]
            hp = [y - b for y, b in zip(Y, lo)]
            rec["frames"] = n
            rec["fine"] = [round(float(np.sqrt((x * x).mean())), 4) for x in hp]
            rec["step"] = [0.0] + [round(float(np.abs(lo[t] - lo[t - 1]).mean()), 4) for t in range(1, n)]
            j = [0.0] * n
            for t in range(1, n - 1):
                d2 = hp[t - 1] - 2 * hp[t] + hp[t + 1]
                j[t] = round(float(np.sqrt((d2 * d2).mean() / 6)), 4)
            rec["jump"] = j
            pg = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
            py = (0.299 * pg[..., 0] + 0.587 * pg[..., 1] + 0.114 * pg[..., 2])
            py = 16 + py * 219 / 255
            pw = py[by:by + bh, bx:bx + bw]
            rec["pic_fine"] = round(float(np.sqrt(((pw - box5(pw)) ** 2).mean())), 4)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(arm, seed, "ok", n, file=sys.stderr)


if __name__ == "__main__":
    main()

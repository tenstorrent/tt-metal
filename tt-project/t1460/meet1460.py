#!/usr/bin/env python3
"""Task 1460, listed only (no pass line): how each chained clip's first frame meets its start picture and its last frame
meets its end picture, on the lossless frames' luma.

meet1460.py rows OUT.json SRC_DIR ARM=PREFIX:TOKEN [ARM=PREFIX:TOKEN ...]
    clip k of an arm is SRC_DIR/PREFIX-fafl-10-TOKEN-s44-c<k>.yuv; start picture: fa-first.png (clip 1) or the clip's own
    .start.png (the last frame of the clip before it); end picture: fa-last.png (clips 1, 3) or fa-first.png (clips 2, 4).
meet1460.py stills OUT.png JOINED_DIR ARM [ARM ...]
    the lower half (the difference video, x8) of JOINED_DIR/joined-ARM.mp4 at the frame before each join and at the join.
"""
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
B = 16  # border left out


def pic_y(path):  # an RGB picture as BT.601 limited-range luma, the clips' own scale
    rgb = np.asarray(Image.open(path).convert("RGB"), np.float32)
    assert rgb.shape[:2] == (H, W), f"{path}: {rgb.shape}"
    return 16.0 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def clip_y(path, f):
    clip = np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)
    return np.asarray(clip[f][:H]).astype(np.float32)


def meet(y, ref):
    a, b = y[B:-B, B:-B], ref[B:-B, B:-B]
    d = a - b
    mse = float((d * d).mean())
    return {"luma": round(float(a.mean() - b.mean()), 2), "mad": round(float(np.abs(d).mean()), 2),
            "mad_less_mean": round(float(np.abs(d - d.mean()).mean()), 2),
            "psnr": round(10 * np.log10(255.0 ** 2 / mse), 2) if mse else 99.0}  # fmt: skip


def rows(out, src, specs):
    first, last = pic_y(f"{src}/fa-first.png"), pic_y(f"{src}/fa-last.png")
    res, txt = {}, []
    txt.append("first frame against its start picture and last frame against its end picture (luma, grey levels; a 16 px border left out)")
    txt.append("start picture: c1 the scene's first picture, c2-c4 the last frame of the clip before; end picture: c1, c3 the last picture, c2, c4 the first")
    for spec in specs:
        arm, rest = spec.split("=")
        prefix, tok = rest.split(":")
        s0, s1, m0, m1, p1 = [], [], [], [], []
        for k in (1, 2, 3, 4):
            n = f"{src}/{prefix}-fafl-10-{tok}-s44-c{k}"
            start = first if k == 1 else pic_y(f"{n}.start.png")
            end = last if k % 2 else first
            a, b = meet(clip_y(f"{n}.yuv", 0), start), meet(clip_y(f"{n}.yuv", 242), end)
            res[f"{arm}{k}"] = {"start": a, "end": b}
            s0.append(a["luma"]), s1.append(b["luma"]), m0.append(a["mad_less_mean"]), m1.append(b["mad_less_mean"]), p1.append(b["psnr"])
        f = lambda v, w="{:+6.2f}": " ".join(w.format(x) for x in v)
        txt.append(f" {arm:<2} frame 0 less start {f(s0)}  (rest after the mean {f(m0, '{:5.2f}')})   frame 242 less end {f(s1)}  "
                   f"(rest {f(m1, '{:5.2f}')}; PSNR {f(p1, '{:5.1f}')} dB)")  # fmt: skip
    json.dump(res, open(out, "w"), indent=1)
    open(out.rsplit(".", 1)[0] + ".txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


def stills(out, jdir, arms):
    cw, ch = 448, 256
    sheet = Image.new("RGB", (40 + 6 * (cw + 4), 20 + len(arms) * (ch + 4)), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((44, 4), "difference video (x8) of each joined clip: the frame before each join (241 to 242) and the join frame (242 to 0), joins 1, 2, 3", fill="black")
    for r, arm in enumerate(arms):
        dr.text((4, 20 + r * (ch + 4) + ch // 2), arm, fill="black")
        for j in (1, 2, 3):
            for c, fr in enumerate((243 * j - 1, 243 * j)):
                raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{jdir}/joined-{arm}.mp4", "-vf",
                                      f"select=eq(n\\,{fr}),crop={W}:{H}:0:{H},scale={cw}:{ch}", "-frames:v", "1", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout  # fmt: skip
                im = Image.frombytes("RGB", (cw, ch), raw)
                sheet.paste(im, (40 + ((j - 1) * 2 + c) * (cw + 4), 20 + r * (ch + 4)))
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    {"rows": rows, "stills": stills}[sys.argv[1]](sys.argv[2], sys.argv[3], sys.argv[4:])

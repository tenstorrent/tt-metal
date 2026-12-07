#!/usr/bin/env python3
"""task 1424: the rows of tt-project/t1424/RULE (old Eros, did it get softer?).

The arithmetic of /home/smarton/chat-run/perframe.py (detail against the start picture, still pixels, flicker) and
of tt-project/t1414/measure1414.py (sign and leaves windows), with frame 96 added. Y = the clip's stored luma.
usage: measure1424.py <rows.jsonl> <name>=<clip>[@<reference name>] ...
  A clip with a reference (same seed, same noise) also gets PSNR and PCC against it over frames 8..last.
  A clip longer than 107 frames gets a second row, read "first107", over its first 107 frames (to set it beside a
  4 s clip). Rows are appended; a name already in the file is skipped.
Run with the shared python_env's python -I through fasth3-cpu.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image

PIC = os.environ.get("PIC", "/home/smarton/chat-run/chili/ex4-first.jpg")
M = 16  # MARGIN: BOX lies inside it, so it changes no window here; named in every row as the method says
BOX = (100, 330, 320, 240)
STATIC = {"sign": (1150, 300, 192), "leaves": (0, 270, 192)}
FRAMES = (8, 24, 96, 120)


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def probe(clip):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,color_range", "-of", "json", clip],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), s.get("color_range") == "pc"


def read_y(clip, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-filter_threads", "4", "-i", clip, "-vf",
                          "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)


_pics = {}


def picture(w, h, full):
    if (w, h, full) not in _pics:
        rgb = np.asarray(cover(Image.open(PIC).convert("RGB"), w, h), dtype=np.float32)
        y601 = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        _pics[(w, h, full)] = y601 if full else 16 + y601 * 219 / 255
    return _pics[(w, h, full)]


def row(Y, full, ref=None):
    n, h, w = Y.shape
    bx, by, bw, bh = BOX
    bx, bw, by, bh = bx * w // 1344, bw * w // 1344, by * h // 768, bh * h // 768
    F = Y[:, by:by + bh, bx:bx + bw].astype(np.float32)
    P = picture(w, h, full)[by:by + bh, bx:bx + bw]
    r = {"n": n, "size": f"{w}x{h}", "BOX": "100,330,320,240", "MARGIN": M}
    for i in FRAMES:
        if i < n:
            r[f"d{i}"] = round(lap(F[i]) / lap(P), 4)  # fur-window detail against the start picture
            r[f"l{i}"] = round(float(F[i].mean() - P.mean()), 3)  # fur-window luma against the start picture
            r[f"w{i}"] = round(lap(Y[i, M:h - M, M:w - M].astype(np.float32)), 2)  # whole-frame detail, no picture
    own = np.abs(blur(F[24]) - blur(F[8])) < 3
    dF = np.abs(np.diff(F[8:], axis=0))  # frames 8 .. last-1
    r["still_pct"] = round(float(own.mean()) * 100, 1)
    r["fl_own"] = round(float(dF[:, own].mean(1).mean()), 4)  # fur flicker on the window's still pixels
    r["fl_all"] = round(float(dF.mean()), 4)
    sx, sy = w / 1344, h / 768
    for name, (x0, y0, S) in STATIC.items():
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
        d = np.diff(Y[8:, b:b + q, a:a + q].astype(np.float32), axis=0)
        r[name] = round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 4)
    r["whole"] = round(float(np.mean([np.abs(Y[i + 1].astype(np.int16) - Y[i]).mean() for i in range(8, n - 1)])), 4)
    if ref is not None and ref.shape == Y.shape:
        se, sa, sb, saa, sbb, sab, cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for i in range(8, n):
            a, b = Y[i].astype(np.float64), ref[i].astype(np.float64)
            se += ((a - b) ** 2).sum(); sa += a.sum(); sb += b.sum()
            saa += (a * a).sum(); sbb += (b * b).sum(); sab += (a * b).sum(); cnt += a.size
        mse = se / cnt
        r["psnr"] = round(10 * math.log10(255 ** 2 / mse), 2) if mse > 0 else 99.0
        cov = sab / cnt - sa / cnt * sb / cnt
        r["pcc"] = round(cov / math.sqrt((saa / cnt - (sa / cnt) ** 2) * (sbb / cnt - (sb / cnt) ** 2)), 5)
    return r


def main(out, items):
    have = set()
    if os.path.exists(out):
        have = {json.loads(line)["name"] for line in open(out) if line.strip()}
    clips, Ys = {}, {}
    for it in items:
        name, clip = it.split("=", 1)
        clip, _, refname = clip.partition("@")
        clips[name] = (clip, refname or None)
    for name, (clip, refname) in clips.items():
        if name in have:
            continue
        w, h, full = probe(clip)
        Y = read_y(clip, w, h)
        ref = None
        if refname:
            if refname not in Ys:
                rw, rh, _ = probe(clips[refname][0])
                Ys[refname] = read_y(clips[refname][0], rw, rh)
            ref = Ys[refname]
        rows = [{"name": name, "read": "whole", "clip": clip, "ref": refname, "bytes": os.path.getsize(clip),
                 **row(Y, full, ref)}]
        if len(Y) > 107:
            rows.append({"name": name, "read": "first107", "clip": clip, "ref": refname,
                         **row(Y[:107], full, None if ref is None else ref[:107])})
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, json.dumps(rows[0]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

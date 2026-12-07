#!/usr/bin/env python3
"""task 1414: the rows of /home/smarton/fasth3/private/blur-olderos/poststep/RULE-POSTSTEP.txt.

The arithmetic of /home/smarton/chat-run/perframe.py (detail, still pixels, flicker) and of
tt-project/t1412/measure1412.py (sign and leaves windows). Y = the clip's stored luma.
usage: measure1414.py <set>...   (s42 s43 s44 l44 card c42 c43 c44) -> $D/rows-<set>.jsonl
Run with the shared python_env's python -I through fasth3-cpu.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image

D = "/home/smarton/fasth3/data/t1414"
PIC = "/home/smarton/chat-run/chili/ex4-first.jpg"
SV = "/home/smarton/fasth3/private/blur-olderos/twopass/clips"
M = 16  # MARGIN: BOX lies inside it, so it changes no window here; named in every row as the rule says
BOX = (100, 330, 320, 240)
STATIC = {"sign": (1150, 300, 192), "leaves": (0, 270, 192)}
ARMS = "K U A1 A2 A3 B1 B2 B3 B2g6 C H HA2 HC".split()
ASIS = {"s42": f"{SV}/q7a-ex4fl-10-sv-s42-raw.mp4", "s43": f"{SV}/q7a-ex4fl-10-sv-s43-raw.mp4",
        "s44": f"{SV}/q7a-ex4fl-10-sv-s44-raw.mp4",
        "card": "/home/smarton/fasth3/private/blur-olderos/cardref/clips/cpu-card-olderos.lossless.mkv",
        "c42": "/home/smarton/chat-run/cb/b1/ttc-s42.mp4", "c43": "/home/smarton/chat-run/cb/b1/ttc-s43.mp4",
        "c44": "/home/smarton/chat-run/cb/b1/ttc-s44.mp4"}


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


def read_y(clip, w, h, back=False):
    vf = ("scale=1344:768:flags=bicubic,format=yuv420p," if back else "") + "extractplanes=y"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-filter_threads", "4", "-i", clip, "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    if back:
        w, h = 1344, 768
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)


_pics = {}


def picture(w, h, full):
    if (w, h, full) not in _pics:
        rgb = np.asarray(cover(Image.open(PIC).convert("RGB"), w, h), dtype=np.float32)
        y601 = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        _pics[(w, h, full)] = y601 if full else 16 + y601 * 219 / 255
    return _pics[(w, h, full)]


def row(Y, full, mask=None, ref=None):
    n, h, w = Y.shape
    bx, by, bw, bh = BOX
    bx, bw, by, bh = bx * w // 1344, bw * w // 1344, by * h // 768, bh * h // 768
    F = Y[:, by:by + bh, bx:bx + bw].astype(np.float32)
    P = picture(w, h, full)[by:by + bh, bx:bx + bw]
    r = {"n": n, "size": f"{w}x{h}", "BOX": "100,330,320,240", "MARGIN": M}
    for i in (8, 24, 120):
        if i < n:
            r[f"d{i}"] = round(lap(F[i]) / lap(P), 4)
            r[f"l{i}"] = round(float(F[i].mean() - P.mean()), 3)
    own = np.abs(blur(F[24]) - blur(F[8])) < 3
    dF = np.abs(np.diff(F[8:], axis=0))  # frames n = 8 .. last-1
    r["still_pct"] = round(float(own.mean()) * 100, 1)
    r["fl_own"] = round(float(dF[:, own].mean(1).mean()), 4)
    r["fl_all"] = round(float(dF.mean()), 4)
    if mask is not None:
        r["fl_ctl"] = round(float(dF[:, mask].mean(1).mean()), 4)
    r["fl_pf"] = round(float(np.mean([np.abs(F[i + 1] - F[i])[own].mean() for i in range(24, n - 1, 4)])), 4)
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
    return r, own


def main(sets):
    for s in sets:
        out = []
        arms = ["K"] if s in ("c42", "c43", "c44") else ARMS
        kclip = f"{D}/{s}/K.mp4"
        w, h, full = probe(kclip)
        Yk = read_y(kclip, w, h)
        rk, kmask = row(Yk, full)
        rk["fl_ctl"] = rk["fl_own"]
        out.append({"set": s, "arm": "K", "read": "out", **rk})
        if s in ASIS:  # the source clip as delivered, no decode+encode of ours
            w0, h0, full0 = probe(ASIS[s])
            r0, _ = row(read_y(ASIS[s], w0, h0), full0, ref=Yk)
            out.append({"set": s, "arm": "asis", "read": "out", **r0})
        for arm in arms[1:]:
            clip = f"{D}/{s}/{arm}.mp4"
            w, h, full = probe(clip)
            if (w, h) == (1344, 768):
                r, _ = row(read_y(clip, w, h), full, mask=kmask, ref=Yk)
                out.append({"set": s, "arm": arm, "read": "out", **r})
            else:
                r, _ = row(read_y(clip, w, h), full)
                out.append({"set": s, "arm": arm, "read": "out", **r})
                r, _ = row(read_y(clip, w, h, back=True), full, mask=kmask, ref=Yk)
                out.append({"set": s, "arm": arm, "read": "back", **r})
        for r in out:
            p = ASIS[s] if r["arm"] == "asis" else f"{D}/{s}/{r['arm']}.mp4"
            r["bytes"] = os.path.getsize(p)
        tmp = f"{D}/.rows-{s}.tmp"
        with open(tmp, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, f"{D}/rows-{s}.jsonl")
        print(s, len(out), "rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

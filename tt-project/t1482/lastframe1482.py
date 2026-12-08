#!/usr/bin/env python3
"""Cell fast-last-frame of the colour rule (RULE.txt, addendum of 23:53 PST 12-07): the last frame of each fast
clip against its case's last picture, const (arm ec) beside as served (arm 2e). CPU only: run through fasth3-cpu.

usage: lastframe1482.py <picture.png> <as-served clip> <const clip> [<as-served .yuv> <const .yuv>]
prints one JSON line: PSNR over RGB and over luma for both arms, and the line L (ec >= 2e - 0.3 dB on RGB).
"""
import json, subprocess, sys
import numpy as np
from PIL import Image

W, H = 1344, 768


def last_frame(path):
    """The last frame ffmpeg decodes from a clip (or from a lossless yuv420p dump) as 8-bit RGB."""
    src = (
        ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-i", path]
        if path.endswith(".yuv")
        else ["-i", path]
    )
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", *src, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    size, last, n = W * H * 3, None, 0
    while len(buf := p.stdout.read(size)) == size:
        last, n = buf, n + 1
    assert p.wait() == 0 and last is not None, f"{path}: no frame decoded"
    return np.frombuffer(last, np.uint8).reshape(H, W, 3).astype(np.float64), n


def psnr(a, b):
    return 10 * np.log10(255.0**2 / np.mean((a - b) ** 2))


def luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114])


def row(pic, clip):
    f, n = last_frame(clip)
    return {"frames": n, "rgb_db": round(psnr(f, pic), 3), "luma_db": round(psnr(luma(f), luma(pic)), 3)}


picture = Image.open(sys.argv[1]).convert("RGB")
if picture.size != (W, H):
    picture = picture.resize((W, H), Image.LANCZOS)
pic = np.asarray(picture, np.float64)
out = {"picture": sys.argv[1], "2e": row(pic, sys.argv[2]), "ec": row(pic, sys.argv[3])}
out["ec_minus_2e_db"] = round(out["ec"]["rgb_db"] - out["2e"]["rgb_db"], 3)
out["L"] = "holds" if out["ec_minus_2e_db"] >= -0.3 else "miss"
if len(sys.argv) > 4:
    out["lossless"] = {"2e": row(pic, sys.argv[4]), "ec": row(pic, sys.argv[5])}
print(json.dumps(out))

"""task 1424: the flicker read of one window on raw frames (no encode): 2x crops sheet, difference video, numbers.
usage: flick1424.py <outdir> <tag> <sign|leaves|fur> [first107] "<name>=<label>:<token>" ...
  reads /home/smarton/fasth3/data/t1424/out/<label>/<label>-<token>.{json,yuv} (stored luma, as measure1424.py)
  <outdir>/flick-<window>-<tag>.png  per clip a column: 2x nearest crops at frames 8, 24, 96, |f25-f24| x8,
                                     |f97-f96| x8 and the mean over frames 8.. of |f(t+1)-f(t)| x16
  <outdir>/flick-<window>-<tag>.mp4  per clip a column: the 2x crop above its |f(t)-f(t-1)| x8 (x264 crf 12)
Prints one json line per clip:
  fl        measure1424.py's number of the window (mean |d - mean d| over frames 8..; fur: all pixels)
  still_pct pixels that stay within 3 grey levels (5x5 blur) of frame 8 at frames 24, 48, 72, 96 and the last
  fl_still  the same number on those pixels only: flicker with the moving content left out
  fl_2nd    mean |f(t+1) - 2 f(t) + f(t-1)| / 2 on those pixels: frame-to-frame alternation, not drift
and, after them, one line per clip with common_pct, fl_common and fl2_common: the last two numbers on the pixels
that are still in every clip of the call (the same pixels in each column).
"""
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

R = "/home/smarton/fasth3/data/t1424/out"
H = 768
WIN = {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192), "fur": (100, 330, 320, 240)}
LB = 18


def blur(a, k=5):
    p = k // 2
    c = np.cumsum(np.cumsum(np.pad(a, ((p + 1, p), (p + 1, p)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def window(label, token, win):
    j = json.load(open(f"{R}/{label}/{label}-{token}.json"))
    n, hh, w = j["raw"]["shape"]
    a = np.memmap(f"{R}/{label}/{label}-{token}.yuv", dtype=np.uint8, mode="r", shape=(n, hh, w))
    x, y, ww, wh = WIN[win]
    noise = j.get("noise_sha256")
    noise = noise[0] if isinstance(noise, list) and noise else noise
    noise = noise.get("video") if isinstance(noise, dict) else noise
    return np.array(a[:, y:y + wh, x:x + ww], dtype=np.float32), str(noise or "")


def on(F, mask):
    d = np.diff(F[8:], axis=0)
    dm = np.abs(d - d.mean((1, 2), keepdims=True))
    s2 = np.abs(F[10:] - 2 * F[9:-1] + F[8:-2]) / 2
    return round(float(dm[:, mask].mean()), 4), round(float(s2[:, mask].mean()), 4)


def numbers(F):
    b8 = blur(F[8])
    still = np.ones(F[0].shape, bool)
    for t in sorted({24, 48, 72, 96, len(F) - 1}):
        if t < len(F):
            still &= np.abs(blur(F[t]) - b8) < 3
    r = {"n": len(F), "fl": on(F, np.ones(F[0].shape, bool))[0], "still_pct": round(float(still.mean()) * 100, 1)}
    if still.sum() >= 200:
        r["fl_still"], r["fl_2nd"] = on(F, still)
    return r, still


def up(a):
    return np.repeat(np.repeat(np.clip(a, 0, 255).astype(np.uint8), 2, 0), 2, 1)


def main(outdir, tag, win, items):
    cut = None
    if items and items[0] == "first107":
        cut, items = 107, items[1:]
    cols, common = [], None
    for it in items:
        name, src = it.split("=", 1)
        label, token = src.split(":", 1)
        F, noise = window(label, token, win)
        F = F[:cut] if cut else F
        r, still = numbers(F)
        common = still if common is None else common & still
        print(json.dumps({"name": name, "window": win, "clip": f"{label}-{token}", "noise": noise[:12], **r}),
              flush=True)
        cols.append((name, F, r))
    for name, F, r in cols:
        c = {"name": name, "window": win, "common_pct": round(float(common.mean()) * 100, 1)}
        if common.sum() >= 200:
            c["fl_common"], c["fl2_common"] = on(F, common)
        print(json.dumps(c), flush=True)
    x, y, ww, wh = WIN[win]
    cw, ch = ww * 2, wh * 2
    rows = [("frame 8", lambda F: F[8]), ("frame 24", lambda F: F[24]), ("frame 96", lambda F: F[96]),
            ("|f25-f24| x8", lambda F: np.abs(F[25] - F[24]) * 8), ("|f97-f96| x8", lambda F: np.abs(F[97] - F[96]) * 8),
            ("mean |f(t+1)-f(t)| x16", lambda F: np.abs(np.diff(F[8:], axis=0)).mean(0) * 16)]
    im = Image.new("L", (len(cols) * cw, len(rows) * (ch + LB)), 0)
    dr = ImageDraw.Draw(im)
    for c, (name, F, r) in enumerate(cols):
        for k, (text, fn) in enumerate(rows):
            im.paste(Image.fromarray(up(fn(F))), (c * cw, k * (ch + LB) + LB))
            dr.text((c * cw + 3, k * (ch + LB) + 3), f"{name} {text} fl {r['fl']}", fill=255)
    im.save(f"{outdir}/flick-{win}-{tag}.png")
    n = min(len(F) for _, F, _ in cols)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                          f"{len(cols) * cw}x{2 * ch}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "12",
                          "-pix_fmt", "yuv420p", f"{outdir}/flick-{win}-{tag}.mp4"], stdin=subprocess.PIPE)
    for t in range(n):
        top = np.concatenate([up(F[t]) for _, F, _ in cols], 1)
        bot = np.concatenate([up(np.abs(F[t] - F[max(t - 1, 0)]) * 8) for _, F, _ in cols], 1)
        p.stdin.write(np.concatenate([top, bot], 0).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        sys.exit("flick1424: ffmpeg failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])

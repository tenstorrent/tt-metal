#!/usr/bin/env python3
"""trace1436.py OUTDIR TAG REF=clip.mp4 NAME=clip.mp4 ...: where the background-flicker number of first1420.py comes from.

first1420.py's 'static text' and 'leaves' are the mean |f[t+1]-f[t]| (grey levels, frames 24..last, each frame's mean step
removed) in two fixed windows: text (1150,300,192) and leaves (0,270,192). A window that moves (a camera push-in) raises the
number as well as a window that shimmers. This script splits the two, per clip and per window:
  step   the same term as first1420.py, by frame range (0-24, 24-60, 60-last; 24-last is first1420.py's own number)
  shift  how far the window's picture moves from one frame to the next, px (phase correlation, sub-pixel), mean over the range
  left   mean |f[t+1] - f[t] moved by that shift| on the window without a 16 px rim: the change that a rigid shift of the
         window does not explain (shimmer, repainting, zoom and warp)
  vsref  for every clip but the first: mean |clip - REF| of the whole frame (grey levels) at frames 0, 8, 24, 60, 96
It also writes OUTDIR/diff-TAG.png: |f[t]-f[t-1]| x 8 of the right-middle part (x 896-1344, y 172-620) at frames 8, 24, 60, 96,
one row per clip, in the order given. Clips are only decoded by ffmpeg. Run with python -I under fasth3-cpu."""
import json, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

WINS = (("text", 1150, 300, 192), ("leaves", 0, 270, 192))
RANGES = (("0-24", 0, 24), ("24-60", 24, 60), ("60-end", 60, None), ("24-end", 24, None))
RIM = 16


def frames(c):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def shift_of(a, b, han):
    """shift (dy, dx) that moves a onto b, sub-pixel, by phase correlation"""
    fa = np.fft.rfft2((a - a.mean()) * han)
    fb = np.fft.rfft2((b - b.mean()) * han)
    x = fb * np.conj(fa)
    x /= np.abs(x) + 1e-6
    c = np.fft.irfft2(x, s=a.shape)
    n = a.shape[0]
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)

    def sub(m, p, q):  # parabola through the peak and its neighbours
        d = m - 2 * p + q
        return 0.0 if abs(d) < 1e-9 else 0.5 * (m - q) / d

    dy = iy + sub(c[(iy - 1) % n, ix], c[iy, ix], c[(iy + 1) % n, ix])
    dx = ix + sub(c[iy, (ix - 1) % n], c[iy, ix], c[iy, (ix + 1) % n])
    if dy > n / 2:
        dy -= n
    if dx > n / 2:
        dx -= n
    return float(dy), float(dx)


def moved(a, dy, dx):
    """a moved by (dy, dx), by a phase ramp (wraps at the rim: the rim is left out by the caller)"""
    n = a.shape[0]
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2j * np.pi * (fy * dy + fx * dx)), s=a.shape)


def window_rows(y, x0, y0, S):
    win = y[:, y0:y0 + S, x0:x0 + S]
    han = np.outer(np.hanning(S), np.hanning(S)).astype(np.float32)
    step, sh, left = [], [], []
    for t in range(len(win) - 1):
        d = win[t + 1] - win[t]
        step.append(float(np.abs(d - d.mean()).mean()))
        dy, dx = shift_of(win[t], win[t + 1], han)
        if abs(dy) > 8 or abs(dx) > 8:  # no trust in a jump of more than 8 px a frame: count the frame as unmoved
            dy = dx = 0.0
        sh.append((dy, dx))
        e = (win[t + 1] - moved(win[t], dy, dx))[RIM:-RIM, RIM:-RIM]
        left.append(float(np.abs(e - e.mean()).mean()))
    out = {}
    for name, a, b in RANGES:
        b = len(step) if b is None else min(b, len(step))
        if a >= b:
            continue
        v = np.array(sh[a:b])
        net = v.sum(0)
        out[name] = {"step": round(float(np.mean(step[a:b])), 3), "shift": round(float(np.hypot(v[:, 0], v[:, 1]).mean()), 3),
                     "net_px": round(float(np.hypot(net[0], net[1])), 2), "left": round(float(np.mean(left[a:b])), 3)}
    return out, step, left


def main():
    outd, tag = sys.argv[1], sys.argv[2]
    pairs = [a.split("=", 1) for a in sys.argv[3:]]
    ref = None
    rows = []
    at = (8, 24, 60, 96)
    X0, Y0, CW, CH = 896, 172, 448, 448
    sheet = Image.new("L", (110 + len(at) * (CW // 2 + 4), len(pairs) * (CH // 2 + 4)), 0)
    dr = ImageDraw.Draw(sheet)
    for i, (name, clip) in enumerate(pairs):
        y = frames(clip)
        row = {"tag": tag, "name": name, "clip": clip, "frames": int(len(y))}
        for wn, x0, y0, S in WINS:
            row[wn], step, left = window_rows(y, x0, y0, S)
            row[wn + "_step_series"] = [round(v, 2) for v in step]
            row[wn + "_left_series"] = [round(v, 2) for v in left]
        if ref is None:
            ref = y
        elif y.shape == ref.shape:
            row["vsref"] = {str(t): round(float(np.abs(y[t] - ref[t]).mean()), 2) for t in (0, 8, 24, 60, 96) if t < len(y)}
        for j, t in enumerate(at):
            if t < len(y):
                d = np.clip(np.abs(y[t, Y0:Y0 + CH, X0:X0 + CW] - y[t - 1, Y0:Y0 + CH, X0:X0 + CW]) * 8, 0, 255).astype(np.uint8)
                sheet.paste(Image.fromarray(d).resize((CW // 2, CH // 2), Image.BOX), (110 + j * (CW // 2 + 4), i * (CH // 2 + 4)))
        dr.text((4, i * (CH // 2 + 4) + 4), name, fill=255)
        rows.append(row)
        print(json.dumps(row), flush=True)
    sheet.save("%s/diff-%s.png" % (outd, tag))
    print("# %s: step = first1420.py's term; shift px a frame; left = step after the window's own shift is taken out" % tag)
    for wn, _, _, _ in WINS:
        print("# %-6s %-8s | %s" % (wn, "clip", " | ".join("%-21s" % (n + " step/shift/left") for n, _, _ in RANGES)))
        for r in rows:
            print("# %-6s %-8s | %s" % (wn, r["name"], " | ".join(
                "%5.2f / %4.2f / %5.2f   " % (r[wn][n]["step"], r[wn][n]["shift"], r[wn][n]["left"]) if n in r[wn] else " " * 21
                for n, _, _ in RANGES)))
    for r in rows:
        if "vsref" in r:
            print("# vsref %-8s %s" % (r["name"], " ".join("%s:%.2f" % kv for kv in r["vsref"].items())))


main()

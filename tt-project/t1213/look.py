#!/usr/bin/env python3
"""look.py OUT SIZE CPU_FRAMES TWIN_YUV: the look of RULE.txt for one pair (task 1213), from the lossless frames.
OUT.mp4: colour on top, |frame n - frame n-1| per channel x 8 directly under it, CPU left, twin right, 1280 px wide,
24 fps. OUT-slow.mp4: the same at 4 fps. OUT-cpu.png / OUT-twin.png: stills, one row per group of 8 (n = 8g+1 .. 8g+8),
each frame with its difference tile under it, labelled n and d[n] (pops.py's 336x192 grey mean |difference|)."""
import importlib.util, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
spec = importlib.util.spec_from_file_location("pops", "/home/smarton/fasth3/private/lx-fl-pops/repro/pops.py")
pops = importlib.util.module_from_spec(spec); spec.loader.exec_module(pops)
out, size, cpu, twin = sys.argv[1:5]
pops.SIZE = size
sw, sh = (int(x) for x in size.split("x"))
TW = 640
TH = int(round(TW * sh / sw / 2)) * 2


def rgb(clip):
    src = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size, "-r", "24", "-i", clip] if clip.endswith(".yuv") else ["-i", clip]
    vf = "scale=%d:%d:flags=lanczos:in_color_matrix=bt601:in_range=tv" % (TW, TH) if clip.endswith(".yuv") else "scale=%d:%d:flags=lanczos" % (TW, TH)
    raw = subprocess.run(["ffmpeg", "-v", "error", *src, "-vsync", "0", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, TH, TW, 3)


def dser(clip):
    y = pops.frames(clip)
    return np.concatenate([[0.0], np.abs(y[1:] - y[:-1]).mean((1, 2))])


sides = [("CPU, authors' code", rgb(cpu), dser(cpu)), ("device twin", rgb(twin), dser(twin))]
N = min(len(s[1]) for s in sides)
diffs = []
for _, f, _ in sides:
    g = f.astype(np.int16)
    diffs.append(np.concatenate([np.zeros_like(f[:1]), np.clip(np.abs(g[1:] - g[:-1]) * 8, 0, 255).astype(np.uint8)]))


def grid(n):
    im = Image.new("RGB", (2 * TW, 2 * TH), "black")
    dr = ImageDraw.Draw(im)
    for i, (name, f, d) in enumerate(sides):
        im.paste(Image.fromarray(f[n]), (i * TW, 0))
        im.paste(Image.fromarray(diffs[i][n]), (i * TW, TH))
        dr.rectangle([i * TW, 0, i * TW + 330, 14], fill="black")
        dr.text((i * TW + 3, 2), "%s  n=%d  n mod 8=%d  d=%.2f" % (name, n, n % 8, d[n]), fill="white")
        dr.rectangle([i * TW, TH, i * TW + 250, TH + 14], fill="black")
        dr.text((i * TW + 3, TH + 2), "|frame n - frame n-1| x 8  (%s)" % name.split(",")[0], fill="white")
    return np.asarray(im)


frames = [grid(n) for n in range(N)]
for path, hold in ((out + ".mp4", 1), (out + "-slow.mp4", 6)):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (2 * TW, 2 * TH), "-r", "24",
                          "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", "-r", "24", path],
                         stdin=subprocess.PIPE)
    for fr in frames:
        for _ in range(hold):
            p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    print("LOOK", path)
SW, SH = 224, int(round(224 * sh / sw / 2)) * 2
for i, (name, f, d) in enumerate(sides):
    rows = (N - 1 + 7) // 8
    sheet = Image.new("RGB", (8 * SW, rows * 2 * SH), "black")
    dr = ImageDraw.Draw(sheet)
    for n in range(1, N):
        x, y = ((n - 1) % 8) * SW, ((n - 1) // 8) * 2 * SH
        sheet.paste(Image.fromarray(f[n]).resize((SW, SH), Image.LANCZOS), (x, y))
        sheet.paste(Image.fromarray(diffs[i][n]).resize((SW, SH), Image.BILINEAR), (x, y + SH))
        dr.rectangle([x, y, x + 92, y + 13], fill="black")
        dr.text((x + 2, y + 1), "n=%d d=%.2f" % (n, d[n]), fill="white")
    path = "%s-%s.png" % (out, "cpu" if i == 0 else "twin")
    sheet.save(path)
    print("LOOK", path)

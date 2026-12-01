"""Sheets of stills for the AI look that marks fur rectangles (task 1068).

One PNG per clip: frames 0, 40 and 80 (the measured segment) at half size, stacked, with a grid every 64 px of the
full frame and its coordinates written every 128 px. No measure is read here.
With --boxes FILE: draws the rectangles and their 96x96 windows of windows.json on full-size crops.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import SCRATCH, calib, clips  # noqa: E402

WIN, STEP = 96, 32


def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,nb_read_packets", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(o[0]), int(o[1]), int(o[2])


def grab(path, idx, w, h):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", f"select={sel}", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def windows(rect):
    x0, y0, x1, y1 = rect
    return [(x, y) for y in range(y0, y1 - WIN + 1, STEP) for x in range(x0, x1 - WIN + 1, STEP)]


def sheet(tag, path, out):
    w, h, n = probe(path)
    idx = [0, 40, 80]  # the measured segment: frames 0-80
    fr = grab(path, idx, w, h)
    im = Image.new("RGB", (w // 2, (h // 2) * 3))
    for k in range(3):
        t = Image.fromarray(fr[k]).resize((w // 2, h // 2), Image.LANCZOS)
        d = ImageDraw.Draw(t, "RGBA")
        for x in range(0, w, 64):
            d.line([(x // 2, 0), (x // 2, h // 2)], fill=(255, 255, 0, 150 if x % 128 == 0 else 70))
            if x % 128 == 0:
                d.text((x // 2 + 2, 1), str(x), fill=(255, 255, 0, 255))
        for y in range(0, h, 64):
            d.line([(0, y // 2), (w // 2, y // 2)], fill=(255, 255, 0, 150 if y % 128 == 0 else 70))
            if y % 128 == 0:
                d.text((2, y // 2 + 1), str(y), fill=(255, 255, 0, 255))
        d.text((w // 2 - 150, h // 2 - 14), f"{tag} f{idx[k]}", fill=(255, 255, 255, 255))
        im.paste(t, (0, k * (h // 2)))
    im.save(f"{out}/{tag}.png")
    return w, h, n


def boxes(tag, path, rects, out):
    """Full-size crops of each rectangle (frames 0, 40, 80 side by side) with its windows numbered."""
    w, h, n = probe(path)
    idx = [0, 40, 80]  # the measured segment: frames 0-80
    fr = grab(path, idx, w, h)
    rows = []
    for rect in rects:
        x0, y0, x1, y1 = rect
        ws = windows(rect)
        row = Image.new("RGB", ((x1 - x0 + 8) * 3, y1 - y0 + 14), (40, 40, 40))
        for k in range(3):
            c = Image.fromarray(fr[k][y0:y1, x0:x1])
            d = ImageDraw.Draw(c, "RGBA")
            for (x, y) in ws:
                d.rectangle([x - x0, y - y0, x - x0 + WIN - 1, y - y0 + WIN - 1], outline=(255, 255, 0, 110))
            row.paste(c, (k * (x1 - x0 + 8), 14))
        ImageDraw.Draw(row).text((2, 1), f"{tag} rect {x0},{y0}-{x1},{y1}  {len(ws)} windows  f{idx}", fill=(255, 255, 255))
        rows.append(row)
    im = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (40, 40, 40))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(f"{out}/{tag}.png")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--boxes":
        rects = json.load(open(sys.argv[2]))
        out = f"{SCRATCH}/boxes"
        os.makedirs(out, exist_ok=True)
        for tag, side, mode, att, path in clips() + calib():
            if rects.get(tag):
                boxes(tag, path, rects[tag], out)
        print("boxes written", out)
    else:
        out = f"{SCRATCH}/stills"
        os.makedirs(out, exist_ok=True)
        meta = {}
        for tag, side, mode, att, path in (calib() if "--calib" in sys.argv else clips()):
            meta[tag] = sheet(tag, path, out)
            print(tag, *meta[tag], flush=True)
        json.dump(meta, open(f"{SCRATCH}/meta{'-calib' if '--calib' in sys.argv else ''}.json", "w"), indent=1)

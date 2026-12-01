#!/usr/bin/env python3
"""Task 1068: do the two sides sit on one luma scale? Pixel format, range tag and luma levels of each clip.

  levels1068.py WINDOWS.json
Frames 0, 40 and 80 of each listed clip as gray (the conversion pitch1068.py and bandnoise.py read), whole frame.
"""
import json
import os
import subprocess
import sys
from statistics import median as med

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import clips  # noqa: E402

KEYS = ("codec_name", "pix_fmt", "color_range", "color_space", "color_transfer")


def main(wfile):
    wins = json.load(open(wfile))
    print("clip                 attention  codec pix_fmt  range space trc      | gray levels, frames 0, 40, 80: min  p1  p50  p99  max  mean   sd  at0%  at255%")
    acc = {}
    for tag, _, mode, att, path in clips():
        if not wins.get(tag):
            continue
        meta = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=" + ",".join(KEYS),
                               "-of", "default=nw=1", path], capture_output=True, text=True, check=True).stdout
        d = dict(l.split("=", 1) for l in meta.split() if "=" in l)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "select='eq(n,0)+eq(n,40)+eq(n,80)'", "-vsync", "passthrough",
                              "-frames:v", "3", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        g = np.frombuffer(raw, np.uint8)
        q = np.percentile(g, [0, 1, 50, 99, 100])
        print(f"{tag:20s} {att:10s} {d.get('codec_name', '?'):5s} {d.get('pix_fmt', '?'):8s} {d.get('color_range', '?'):5s} "
              f"{d.get('color_space', '?'):5s} {d.get('color_transfer', '?'):8s} | {q[0]:28.0f} {q[1]:3.0f}  {q[2]:3.0f}  {q[3]:3.0f}  {q[4]:3.0f} "
              f"{g.mean():5.1f} {g.std():4.1f}  {100 * (g == 0).mean():4.2f}  {100 * (g == 255).mean():5.2f}", flush=True)
        side = "ours" if tag.startswith("ours") else "Chili's text-to-video" if mode == "t2v" else "Chili's image-started"
        acc.setdefault(side, []).append((q[1], q[2], q[3], g.mean(), g.std()))
    for side, v in acc.items():
        m = [med(x) for x in zip(*v)]
        print(f"median, {side} ({len(v)} clips): p1 {m[0]:.0f}  p50 {m[1]:.0f}  p99 {m[2]:.0f}  mean {m[3]:.1f}  sd {m[4]:.1f}")


if __name__ == "__main__":
    main(sys.argv[1])

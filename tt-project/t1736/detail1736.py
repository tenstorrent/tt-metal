#!/usr/bin/env python3
"""Sharpness of a clip on its own (task 1736, the addendum's sharpness line for text jobs, which
have no start picture): at frames 8, 24 and 120, hair-scale detail = mean |3x3 Laplacian| of luma
(0-255) and edge-scale detail = mean gradient magnitude of luma at half size.
usage: detail1736.py <clip.mp4>...   prints one line a clip: name, hair f8 f24 f120, edge f8 f24 f120
"""
import subprocess, sys
import numpy as np

FR = (8, 24, 120)


def frames(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    sel = "+".join(f"eq(n\\,{f})" for f in FR)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{sel}',format=gray", "-vsync", "0",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).astype(np.float32)
    return a.reshape(-1, h, w)


def hair(y):
    lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    return float(np.abs(lap).mean())


def edge(y):
    h, w = y.shape
    s = y[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    gx = s[1:-1, 2:] - s[1:-1, :-2]
    gy = s[2:, 1:-1] - s[:-2, 1:-1]
    return float(np.hypot(gx, gy).mean() / 2)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        fs = frames(path)
        if len(fs) != len(FR):
            print(f"{path.rsplit('/', 1)[-1]} n/a: {len(fs)} of {len(FR)} frames read")
            continue
        print(path.rsplit("/", 1)[-1], "hair", " ".join(f"{hair(y):.3f}" for y in fs), "edge", " ".join(f"{edge(y):.3f}" for y in fs))

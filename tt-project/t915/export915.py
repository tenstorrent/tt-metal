#!/usr/bin/env python
"""t915: mp4s from two decoders' yuv420p planes of the same latents: <tag>_ours.mp4, <tag>_sol.mp4 and the
side-by-side <tag>_sbs.mp4 (ours left, Sol-H3-VAE right). Same x264 settings for both; the first --frames frames.

  export915.py --ours PLANES.npy --sol PLANES.npy --frames N --out-dir DIR --tag TAG [--fps 24]
"""
import argparse
import os
import subprocess

import numpy as np

ap = argparse.ArgumentParser()
for name in ("ours", "sol", "out-dir", "tag"):
    ap.add_argument(f"--{name}", required=True)
ap.add_argument("--frames", type=int, default=0)
ap.add_argument("--fps", type=int, default=24)
args = ap.parse_args()
a, b = np.load(args.ours, mmap_mode="r"), np.load(args.sol, mmap_mode="r")
assert a.shape[1:] == b.shape[1:], (a.shape, b.shape)
n = min(args.frames or b.shape[0], a.shape[0], b.shape[0])
h, w = a.shape[1] * 2 // 3, a.shape[2]
os.makedirs(args.out_dir, exist_ok=True)


def split(frame):
    flat = np.asarray(frame).reshape(-1)
    m = h * w
    return flat[:m].reshape(h, w), flat[m : m + m // 4].reshape(h // 2, w // 2), flat[m + m // 4 :].reshape(h // 2, w // 2)


def encode(name, width, frames):
    path = os.path.join(args.out_dir, f"{args.tag}_{name}.mp4")
    cmd = ["/usr/bin/ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{h}",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-threads", "4",
           "-pix_fmt", "yuv420p", "-colorspace", "smpte170m", "-color_range", "tv", "-movflags", "+faststart", path + ".tmp.mp4"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f)
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {path}")
    os.replace(path + ".tmp.mp4", path)
    print(f"[t915] wrote {path} ({n} frames)", flush=True)


encode("ours", w, (np.asarray(a[i]).tobytes() for i in range(n)))
encode("sol", w, (np.asarray(b[i]).tobytes() for i in range(n)))
encode("sbs", 2 * w, (b"".join(np.hstack(pair).tobytes() for pair in zip(split(a[i]), split(b[i]))) for i in range(n)))

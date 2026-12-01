#!/usr/bin/env python3
"""spectrum1064.py: how much picture detail each clip holds at each spatial frequency (task 1064, CPU only).

  spectrum1064.py measure OUT.jsonl TAG=CLIP[@x:y] ...   one JSON line per clip (a TAG already in OUT is skipped)
  spectrum1064.py table OUT.jsonl BASE_TAG TAG ...       power of each TAG over BASE_TAG by frequency

Every 6th frame, luma through ffmpeg -> gray. Whole frame: 256x256 Hann windows on a 128 px step; the fur window:
its own 128x128 with a Hann window. Power is averaged over windows and frames, then over rings of radial frequency
(cycles per pixel, 0 to 0.5 in 32 rings), and along the horizontal and the vertical axis alone (the 5 rows or
columns nearest the axis). A picture enlarged by s from a smaller render has almost no power above 0.5 / s cycles
per pixel on both axes (s = 1.3: above 0.385), whatever the encoder does to a picture that had it.
Temporal split in the fur window, from all frames: for each ring the power of the per-pixel time mean over a 3-frame
run (what stays) and of the residue (what changes from frame to frame).
"""
import json
import os
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)

import numpy as np

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
RINGS = 32


def frames(path):
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w)


def rings(p):
    """Mean power by ring of radial frequency, and along each axis, of a square power map (fft order)."""
    n = p.shape[0]
    f = np.fft.fftfreq(n)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    r = np.hypot(fy, fx)
    idx = np.minimum((r / 0.5 * RINGS).astype(int), RINGS)  # ring RINGS = the corners beyond 0.5
    rad = [float(p[idx == k].mean()) for k in range(RINGS)]
    ax = np.minimum((np.abs(f) / 0.5 * RINGS).astype(int), RINGS - 1)
    near = np.abs(f) <= 2.0 / n
    hor = [float(p[near][:, ax == k].mean()) for k in range(RINGS)]
    ver = [float(p[:, near][ax == k, :].mean()) for k in range(RINGS)]
    return rad, hor, ver


def power(tiles):
    n = tiles.shape[-1]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    t = tiles.astype(np.float32)
    t = t - t.mean(axis=(-2, -1), keepdims=True)
    return (np.abs(np.fft.fft2(t * win)) ** 2).mean(axis=0) / float((win ** 2).sum())


def measure_clip(tag, path, win):
    g = frames(path)
    n, h, w = g.shape
    acc = np.zeros((256, 256))
    used = 0
    for t in range(0, n, 6):
        tiles = np.stack([g[t, y:y + 256, x:x + 256] for y in range(0, h - 255, 128) for x in range(0, w - 255, 128)])
        acc += power(tiles)
        used += 1
    rad, hor, ver = rings(acc / used)
    out = {"tag": tag, "clip": path, "frames_used": used, "whole": {"radial": rad, "horizontal": hor, "vertical": ver}}
    if win:
        x, y = win
        fur = g[:, y:y + 128, x:x + 128].astype(np.float32)
        rad, hor, ver = rings(power(fur))
        m = n // 3 * 3
        tri = fur[:m].reshape(m // 3, 3, 128, 128)
        stay = tri.mean(axis=1)
        move = (tri - stay[:, None]).reshape(m, 128, 128)
        out["fur"] = {"radial": rad, "horizontal": hor, "vertical": ver,
                      "stays_radial": rings(power(stay))[0], "changes_radial": rings(power(move))[0]}
    return out


def measure(out_path, specs):
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["tag"] for line in open(out_path) if line.strip()}
    for spec in specs:
        tag, _, rest = spec.partition("=")
        if tag in done:
            print("skip", tag, flush=True)
            continue
        path, _, win = rest.partition("@")
        row = measure_clip(tag, path, [int(v) for v in win.split(":")] if win else None)
        with open(out_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print("done", tag, flush=True)


def table(out_path, base, tags):
    rows = {json.loads(line)["tag"]: json.loads(line) for line in open(out_path) if line.strip()}
    edges = [(k + 0.5) / RINGS * 0.5 for k in range(RINGS)]
    for region, keys in (("whole", ("radial", "horizontal", "vertical")), ("fur", ("radial", "stays_radial", "changes_radial"))):
        for key in keys:
            if region not in rows[base]:
                continue
            print("%s, %s: power of each clip over %s, by frequency (cycles per pixel)" % (region, key, base))
            print("%-8s %-12s %s" % ("freq", base + " power", " ".join("%-18s" % t for t in tags)))
            for k in range(1, RINGS, 2):
                b = rows[base][region][key][k]
                print("%-8.3f %-12.3g %s" % (edges[k], b, " ".join("%-18.2f" % (rows[t][region][key][k] / b) if region in rows[t] else "%-18s" % "-" for t in tags)))
            print()


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)

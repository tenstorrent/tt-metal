#!/usr/bin/env python3
"""pub1420.py OUT.json CLIP...: the published-clip figures of RULE-1420.txt, per clip, from its Y plane as stored.

sharp:   variance of the Laplacian of the whole frame (16-pixel border left out), mean over frames 8, 24 and the middle
         frame; each of the three is printed too.
still:   share of the frame with |blur(Y[24]) - blur(Y[8])| < 3 (5x5 mean), the still mask of perframe.py.
flicker: mean over i = 24, 28, ... of |Y[i+1] - Y[i]| on the still pixels, only where at least 20% of the frame is
         still; else "camera moves: no flicker number".
cuts:    frames whose mean |Y[i] - Y[i-1]| is over 5 times the clip's median step and over 8 grey levels (a reading
         aid: a clip with cuts is several shots, and the still mask of frames 8 and 24 holds for the first shot only).
Run with python -I; the clips are untrusted data and are only decoded by ffmpeg."""
import json
import subprocess
import sys

import numpy as np

M = 16


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def probe(c):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,color_range,r_frame_rate,bit_rate,codec_name", "-of", "json", c],
                       capture_output=True, text=True)
    return json.loads(r.stdout)["streams"][0]


def main():
    out, clips = sys.argv[1], sys.argv[2:]
    rows = []
    for c in clips:
        s = probe(c)
        w, h = int(s["width"]), int(s["height"])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", c, "-vf", "extractplanes=y", "-f",
                              "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
        n = len(raw) // (w * h)
        Y = np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)[:, M:-M, M:-M]
        f = lambda i: Y[i].astype(np.float32)
        mid = n // 2
        sharp = {i: lap(f(i)) for i in (8, 24, mid)}
        still = np.abs(blur(f(24)) - blur(f(8))) < 3
        share = float(still.mean())
        steps = np.array([float(np.abs(f(i) - f(i - 1)).mean()) for i in range(1, n)])
        med = float(np.median(steps))
        cuts = [int(i + 1) for i in np.nonzero((steps > 5 * med) & (steps > 8))[0]]
        row = {"clip": c.split("/")[-1], "width": w, "height": h, "frames": n, "fps": s.get("r_frame_rate"),
               "codec": s.get("codec_name"), "bit_rate": s.get("bit_rate"), "range": s.get("color_range"),
               "sharp_frames": {str(i): round(v, 1) for i, v in sharp.items()},
               "sharp_mean": round(float(np.mean(list(sharp.values()))), 1),
               "still_share": round(share, 3), "median_step": round(med, 2), "cuts": cuts,
               "mean_luma": {str(i): round(float(f(i).mean()), 1) for i in (0, 8, 24, mid, n - 1)}}
        if share >= 0.20:
            row["flicker_still"] = round(float(np.mean([np.abs(f(i + 1) - f(i))[still].mean()
                                                        for i in range(24, n - 1, 4)])), 3)
        else:
            row["flicker_still"] = None
        rows.append(row)
        print("PUB " + json.dumps(row), flush=True)
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()

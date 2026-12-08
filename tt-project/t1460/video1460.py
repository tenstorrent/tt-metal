#!/usr/bin/env python3
"""video1460.py OUT_DIR [ARM...]: one joined video per arm of the chained test (task 1460): the four clips one after
another (972 frames, none dropped at a join), and directly below it the difference video: this frame minus the one
before, absolute, times 8 (in RGB, as task 1448's difference clips; the first frame's is black; at a join it is the
last frame of one clip against the first of the next). The lower left corner of the difference half names clip and frame.
Same encode for every arm: x264 veryfast crf 17, no B-frames, mbtree off, 24 fps, 1344 x 1536, no sound.
Arms as joins1460.py: T1460_ARMSPEC="ARM=PREFIX:TOKEN,..." (default "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e"; no ARM given:
all of them), frames from /home/smarton/fasth3/data/t1460/out/<PREFIX>/<PREFIX>-fafl-10-<TOKEN>-s44-c<k>.yuv (T1460_SRC:
one folder for all arms).
Run with python -I."""
import os
import subprocess
import sys

import cv2
import numpy as np

W, H, FPS = 1344, 768, 24
SRC = os.environ.get("T1460_SRC")  # one folder for all arms (a dry run); unset: out/<PREFIX> of each arm
SPEC = [s.split("=", 1) for s in os.environ.get("T1460_ARMSPEC", "S=srv:f4-eu,R=srv:f3-eu,F=srv:f3r1-2e").split(",")]
PFX = {a: v.split(":", 1)[0] for a, v in SPEC}
TOK = {a: v.split(":", 1)[1] for a, v in SPEC}
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
odir = sys.argv[1]
os.makedirs(odir, exist_ok=True)
for a in sys.argv[2:] or tuple(a for a, _ in SPEC):
    out = f"{odir}/joined-{a}.mp4"
    if os.path.exists(out) and os.path.getsize(out) > 0:
        continue
    tmp = out + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                          "-s", f"{W}x{2 * H}", "-r", str(FPS), "-i", "-", *X264, "-an", tmp], stdin=subprocess.PIPE)
    prev, n = None, 0
    for k in (1, 2, 3, 4):
        clip = np.memmap(f"{SRC or '/home/smarton/fasth3/data/t1460/out/' + PFX[a]}/{PFX[a]}-fafl-10-{TOK[a]}-s44-c{k}.yuv",
                         np.uint8, "r").reshape(-1, H * 3 // 2, W)
        for f in range(clip.shape[0]):
            fr = np.ascontiguousarray(clip[f])
            rgb = cv2.cvtColor(fr, cv2.COLOR_YUV2RGB_I420).astype(np.int16)
            d = np.zeros((H, W, 3), np.uint8) if prev is None else np.clip(np.abs(rgb - prev) * 8, 0, 255).astype(np.uint8)
            prev = rgb
            cv2.putText(d, f"{a} clip {k} frame {f:03d}", (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            low = cv2.cvtColor(d, cv2.COLOR_RGB2YUV_I420)
            p.stdin.write(fr[:H].tobytes() + low[:H].tobytes()                                  # Y: clip over difference
                          + fr[H:H + H // 4].tobytes() + low[H:H + H // 4].tobytes()            # U
                          + fr[H + H // 4:].tobytes() + low[H + H // 4:].tobytes())             # V
            n += 1
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed on {out}")
    os.rename(tmp, out)
    print(f"joined {a}: {n} frames, {os.path.getsize(out) / 1e6:.1f} MB, {out}", flush=True)

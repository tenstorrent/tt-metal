#!/usr/bin/env python3
"""Line B of tt-project/t1523/RULE.txt: chroma gain of a clip against the start picture.

  colour1523.py PICTURE OUT.jsonl NAME=CLIP [NAME=CLIP ...]

CLIP is a raw-export mp4 (the reading the rule names) or 243 frames of 1344x768 I420 (.yuv, the lossless
frames, given beside it). One JSON line per clip: the gain at frames 0 1 2 4 8 24 48 120, the least and
the greatest of the every-frame series over frames 0-120 with their frames, the series itself, and the
rule's verdict for that clip. decode_frames, mag and picture_frame are task 1487's (ramp1487.py,
confirm1487.py), copied unchanged so this file reads the same number as the served recipe's rows.
"""
import json
import subprocess
import sys

import numpy as np

M = 8
H, W = 768, 1344
FR = (0, 1, 2, 4, 8, 24, 48, 120)
LO, HI_EARLY, HI = 0.988, 1.006, 1.019  # RULE.txt, Line B


def decode_frames(mp4):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", mp4], capture_output=True, text=True, check=True)  # fmt: skip
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", mp4, "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w), raw, h, w


def mag(f, h, w):
    q = h // 4
    u, v = (f[a : a + q].reshape(h // 2, w // 2).astype(np.float32)[M:-M, M:-M] for a in (h, h + q))
    return float(np.hypot(u - 128, v - 128).mean())


def picture_frame(pic, h, w):
    vf = f"scale={w}:{h}:flags=lanczos,format=yuv420p"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", pic, "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)


def load(path):
    if path.endswith(".yuv"):
        return np.fromfile(path, np.uint8).reshape(-1, H * 3 // 2, W)
    vid, _, h, w = decode_frames(path)
    assert (h, w) == (H, W), (path, h, w)
    return vid


def main(pic, out, *clips):
    pm = mag(picture_frame(pic, H, W), H, W)
    with open(out, "a") as f:
        for spec in clips:
            name, path = spec.split("=", 1)
            vid = load(path)
            s = [mag(vid[k], H, W) / pm for k in range(121)]
            row = {k: round(s[k], 4) for k in FR}
            early_ok = all(LO <= s[k] <= HI_EARLY for k in FR if k != 120)
            series_ok = all(LO <= x <= HI for x in s)
            rec = {"name": name, "clip": path, "frames_read": int(vid.shape[0]), "picture_mag": round(pm, 4),
                   "gain": row, "series_min": [round(min(s), 4), int(np.argmin(s))],
                   "series_max": [round(max(s), 4), int(np.argmax(s))],
                   "inside_band_frames": int(sum(LO <= x <= HI for x in s)),
                   "line_B": "PASS" if early_ok and series_ok else "MISS",
                   "series": [round(x, 4) for x in s]}  # fmt: skip
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(name, " ".join(f"{row[k]:.3f}" for k in FR), "min", rec["series_min"], "max", rec["series_max"],
                  rec["line_B"], flush=True)  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])

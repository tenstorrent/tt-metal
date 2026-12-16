#!/usr/bin/env python3
"""Task 1940: the reference recipe's final video latents (1, 24, F, H, W) as the rows xdec1940.py decodes.

  lat2rows1940.py IN.npy OUT.lat.npy OUT.json "<where the latents are from>"
  lat2rows1940.py --selftest DEVICE_ROWS.npy COND_ROWS     (rows -> video -> rows gives the same rows back)

xdec1940.py reads rows (tokens, 96) with a json `decode_geometry` [frames, height, width, condition rows] and turns
them into the video layout itself; this is the inverse of that step, so the decode script on the box stays as it is.
"""
import hashlib
import json
import sys

import numpy as np


def to_video(rows, f, h, w):
    return rows.reshape(1, f, h // 2, w // 2, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, f, h, w)


def to_rows(video):
    _, c, f, h, w = video.shape
    return np.ascontiguousarray(video.reshape(1, c, f, 1, h // 2, 2, w // 2, 2).transpose(0, 2, 4, 6, 1, 3, 5, 7)
                                .reshape(f * (h // 2) * (w // 2), c * 4))


if sys.argv[1] == "--selftest":
    rows = np.load(sys.argv[2]).reshape(-1, 96)[int(sys.argv[3]):]
    back = to_rows(to_video(rows, 72, 48, 84))
    assert back.shape == rows.shape and np.array_equal(back, rows), "round trip differs"
    print("SELFTEST ok", rows.shape)
    sys.exit(0)

src, out, out_json, origin = sys.argv[1:5]
video = np.load(src)
assert video.ndim == 5 and video.shape[:2] == (1, 24) and video.shape[3] % 2 == 0 and video.shape[4] % 2 == 0, video.shape
assert np.isfinite(video).all(), "latents hold a value that is not finite"
rows = to_rows(video.astype(np.float32))
assert np.array_equal(to_video(rows, *video.shape[2:]), video.astype(np.float32))
np.save(out, rows)
rec = {"decode_geometry": [int(video.shape[2]), int(video.shape[3]), int(video.shape[4]), 0], "from": origin,
       "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "rows_shape": list(rows.shape),
       "std": round(float(rows.std()), 4)}
json.dump(rec, open(out_json, "w"))
print("ROWS " + json.dumps(rec))

"""safe1230.py <out.jsonl> <clip.mp4> <first picture> [<last picture>|-]: the figures RULE.txt (ii) asks of a clip, CPU only.
The clip is decoded by ffmpeg to yuv420p (its Y plane as stored, TV range). A picture is cover-cropped to the clip
(LANCZOS) and its BT.601 luma mapped to TV range, as /home/smarton/chat-run/method.py does. One JSON line:
  first / last: frame 0 against the first picture and the last frame against the last one: mean-luma offset (frame minus
                picture, grey levels), detail (variance of the Laplacian as a share of the picture's) and the Y PSNR;
  curve:        mean luma of every frame; runs of frames under 0.85 x frame 0's and the longest one;
  jumps:        frames whose mean luma is more than 3 grey levels from the mean of their two neighbours, and the largest."""
import json
import math
import subprocess
import sys

import numpy as np
from PIL import Image


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def picture_y(path, w, h):
    rgb = np.asarray(cover(Image.open(path).convert("RGB"), w, h), dtype=np.float64)
    return 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255


def side(frame, pic):
    mse = float(((frame - pic) ** 2).mean())
    return {"offset": round(float(frame.mean() - pic.mean()), 2), "detail": round(lap(frame) / lap(pic), 3),
            "psnr_y": round(10 * math.log10(255.0**2 / mse), 2) if mse else None}


def runs(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append([start, i - 1])
            start = None
    return out


def measure(clip, first, last, w=1344, h=768):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         check=True, capture_output=True).stdout
    fs = w * h * 3 // 2
    y = np.frombuffer(raw, np.uint8)[: len(raw) // fs * fs].reshape(-1, h * 3 // 2, w)[:, :h]
    mean = np.array([f.mean(dtype=np.float64) for f in y])
    rec = {"clip": clip.split("/")[-1], "frames": int(len(mean)), "first": side(y[0].astype(np.float64), picture_y(first, w, h))}
    if last not in (None, "-"):
        rec["last"] = side(y[-1].astype(np.float64), picture_y(last, w, h))
    low = runs(mean < 0.85 * mean[0])
    dev = np.abs(mean[1:-1] - (mean[:-2] + mean[2:]) / 2)
    at = int(dev.argmax()) + 1
    rec.update(y0=round(float(mean[0]), 2), y_min=round(float(mean.min()), 2), y_min_at=int(mean.argmin()), y_last=round(float(mean[-1]), 2),
               runs_under_085=low, longest_run_under_085=max([b - a + 1 for a, b in low], default=0),
               jump_max=round(float(dev.max()), 2), jump_max_at=at,
               jumps_over_3=[[int(i) + 1, round(float(v), 2)] for i, v in enumerate(dev) if v > 3],
               y=[round(float(v), 2) for v in mean])
    return rec


if __name__ == "__main__":
    out, clip, first = sys.argv[1:4]
    rec = measure(clip, first, sys.argv[4] if len(sys.argv) > 4 else None)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "y"}))

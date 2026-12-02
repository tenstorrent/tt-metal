#!/usr/bin/env python3
"""method1124.py: one clip's numbers in the forms of the standing model accuracy method (user msg 2382), for
look1124.py (printed) and sheet1124.py (numbers.json, TABLE.txt, the difference videos).

  sharpness   variance of the Laplacian (first.py's lap() on ffmpeg's gray frames), frames 0-24, as a share of frame 24
              and, with a start picture, as a share of the picture's own: the picture goes through the same codec as
              the clip (one frame) and the same gray read, so a faithful copy reads 1.00.
  luma fits   frames 0, 8, 24, 120: Y as stored (dark.py's read, 5x5 means) = gain * picture's BT.601 luma + offset on
              dark.py's still pixels; a faithful TV-range copy is 0.859 * picture + 16. Shadows (picture under 64) and
              highlights (picture over 160) apart: the mean of Y minus that faithful copy, in grey levels.
  mean luma   the mean of Y as stored, every frame.
  static      still-camera clips: first.py's two windows (sign text, leaves) scaled to the clip, frames 24 to the last,
              mean |frame - the one before| in grey levels with each frame's brightness step removed.
  difference  difference_video(): each frame minus the one before, absolute value per colour channel, times 8, the
              first frame black so it plays in step with the colour clip; encoded as the colour clip is.
"""
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]  # the served stream recipe
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}  # first.py's, on 1344x768
FAITHFUL = (219 / 255, 16.0)


def size(clip):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json",
                        str(clip)], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["width"]), int(s["height"])


def read(clip, w, h, fmt):
    """Frames of a clip as float32: 'gray' (first.py's read) or 'yuv420p' (the Y plane as stored, dark.py's read)."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", fmt, "-"],
                         capture_output=True, check=True).stdout
    per = w * h if fmt == "gray" else w * h * 3 // 2
    return np.frombuffer(raw, np.uint8).reshape(-1, per)[:, : w * h].reshape(-1, h, w).astype(np.float32)


def lap(f):  # first.py's
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def blur(x):  # dark.py's 5x5 mean
    k = 5
    c = np.cumsum(np.cumsum(np.pad(x, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def cover(img, w, h):  # dark.py's
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def picture_gray(pic, codec):
    with tempfile.TemporaryDirectory() as tmp:
        pic.save(f"{tmp}/p.png")
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", f"{tmp}/p.png", "-frames:v", "1", *codec, f"{tmp}/p.mkv"], check=True)
        return read(f"{tmp}/p.mkv", *pic.size, "gray")[0]


def method(clip, picture=None, codec=X264, still_camera=False):
    w, h = size(clip)
    g, y = read(clip, w, h, "gray"), read(clip, w, h, "yuv420p")
    sharp = [lap(f) for f in g[:25]]
    out = {"frames": len(g), "sharpness_f24": round(sharp[24], 1),
           "sharpness_f0_24_share_of_f24": [round(s / sharp[24], 3) for s in sharp],
           "mean_luma": [round(float(v), 2) for v in y.mean((1, 2))]}
    if still_camera:
        for name, (x0, y0, side) in WINDOWS.items():
            a, b, q = int(x0 * w / 1344), int(y0 * h / 768), int(side * w / 1344)
            d = np.diff(g[24:, b : b + q, a : a + q], axis=0)
            out[f"static_{name}"] = round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3)
    if picture:
        pic = cover(Image.open(picture).convert("RGB"), w, h)
        own = lap(picture_gray(pic, codec))
        out["picture_sharpness"] = round(own, 1)
        out["sharpness_f0_24_share_of_picture"] = [round(s / own, 3) for s in sharp]
        x = blur(np.asarray(pic, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
        last = min(120, len(y) - 1)
        b = {i: blur(y[i]) for i in (0, 8, 24, last)}
        still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[last] - b[24]) < 6)
        out["still_pixels_share"] = round(float(still.mean()), 3)
        out["luma_fit_against_picture"] = {}
        for i in (0, 8, 24, last):
            gain, offset = np.polyfit(x[still], b[i][still], 1)
            off = b[i] - (FAITHFUL[0] * x + FAITHFUL[1])
            ends = {name: (round(float(off[m].mean()), 2) if m.sum() >= 100 else None)
                    for name, m in (("shadows", still & (x < 64)), ("highlights", still & (x > 160)))}
            out["luma_fit_against_picture"][f"f{i}"] = {"gain": round(float(gain), 3), "offset": round(float(offset), 1), **ends}
    return out


def lines(m):
    """The printed form of method()'s numbers."""
    def row(v):
        return " ".join(f"{s:.2f}" for s in v)

    curve = m["mean_luma"]
    out = ["sharpness f0-24 / frame 24: " + row(m["sharpness_f0_24_share_of_f24"])]
    if "picture_sharpness" in m:
        out.append(f"sharpness f0-24 / the start picture's own ({m['picture_sharpness']:.0f}): " + row(m["sharpness_f0_24_share_of_picture"]))
        out.append(f"luma against the picture on still pixels ({m['still_pixels_share']:.0%} of the frame; faithful 0.859 x + 16): "
                   + "; ".join(f"{k} {v['gain']:.3f} x {v['offset']:+.1f}, shadows {v['shadows']}, highlights {v['highlights']}"
                               for k, v in m["luma_fit_against_picture"].items()))
    out.append(f"mean luma (Y as stored): f0 {curve[0]:.1f}, then against f0: "
               + " ".join(f"{i}:{curve[i] - curve[0]:+.1f}" for i in (1, 2, 4, 8, 12, 24, 48, 120) if i < len(curve)))
    if "static_text" in m:
        out.append(f"static windows, mean change a frame (grey levels): sign text {m['static_text']}, leaves {m['static_leaves']}")
    return out


def difference_video(frames, clip, codec=X264):
    """frames: uint8 RGB (n, h, w, 3)."""
    d = np.abs(np.diff(frames.astype(np.int16), axis=0)) * 8
    d = np.concatenate([np.zeros_like(d[:1]), d]).clip(0, 255).astype(np.uint8)
    h, w = frames.shape[1:3]
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", "24",
                    "-i", "pipe:0", *codec, str(clip)], input=d.tobytes(), check=True)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-free picture measures for a finished H3 clip (ffmpeg + numpy; no device, no model).

Each measure takes luma frames, an (n, h, w) float32 array, and its scene windows as arguments (x, y, w, h in
1344x768 units, scaled to the clip's size). `load()` says how the clip's frames are read for each measure: the
reading is part of the number, so it is kept per measure. Command line, one JSON line per clip:

    python -m models.tt_dit.tests.models.ltx.tools.h3_clip_measures cadence clip.mp4 ...
    python -m models.tt_dit.tests.models.ltx.tools.h3_clip_measures bands --pic start.jpg clip.mp4 ...
    python -m models.tt_dit.tests.models.ltx.tools.h3_clip_measures thin --pic start.jpg \\
        --window sign=1150,300,192,192 clip.mp4

Measures (names in `MEASURES`): cadence (held frames and cadence), first_frames and
picture_offsets (first-frames luma and detail against the start picture), still_flicker and window_flicker,
bands, edge_steepness, thin_lines, tail_step. Background stability is h3_bg_stability.py (needs OpenCV).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage as nd

W0, H0 = 1344, 768


def probe(path):
    """(width, height, full_range) of the first video stream."""
    s = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,color_range",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"][0]
    return int(s["width"]), int(s["height"]), s.get("color_range") == "pc"


def read_luma(path, vf, size, extra=()):
    """Frames through the ffmpeg filter `vf` as gray bytes, every frame kept (-vsync 0): (n, h, w) float32."""
    w, h = size
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            *(["-vf", vf] if vf else []),
            "-vsync",
            "0",
            *extra,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[: n * w * h].reshape(n, h, w).astype(np.float32)


def select(frames):
    return "select='%s'," % "+".join("eq(n\\,%d)" % n for n in frames)


def cover(img, w, h):
    k = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * k)), max(h, math.ceil(img.height * k))
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x0, y0, x0 + w, y0 + h))


def picture_luma(path, w, h, full_range=True):
    """BT.601 luma of the start picture, cover-cropped to the clip, in the clip's range (16-235 unless full)."""
    rgb = np.asarray(cover(Image.open(path).convert("RGB"), w, h), dtype=np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return y if full_range else 16 + y * 219 / 255


def window(win, w, h):
    """A (x, y, w, h) window in 1344x768 units as slices of a w x h frame."""
    x, y, ww, hh = win
    sx, sy = w / W0, h / H0
    return slice(int(y * sy), int(y * sy) + int(hh * sy)), slice(int(x * sx), int(x * sx) + int(ww * sx))


def lap(f, margin=0):
    if margin:
        f = f[margin:-margin, margin:-margin]
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def box_mean(a, k=5):
    """k x k mean, the border edge-padded (edge steepness)."""
    a = np.pad(a, k // 2, mode="edge")
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def box_mean_shifted(a, k=5):
    """k x k mean over the window that starts at each pixel, zero-padded: what the still-pixel mask has always used
    (its numbers are quoted, so it is kept as is)."""
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


# --- held frames and cadence -------------------------------------------------------------------------------------
def cadence(y):
    """y: frames at half size. step[t] = mean |f[t+1]-f[t]| from step 8 on. pulse = median over t of
    max(step[t-1..t+2]) / (min + 0.05) (1 = even motion); held = share of steps under 25% of their neighbours'
    mean; period = p in 2..8 whose groups of steps (t mod p) differ most, with that max/min group-mean ratio (a
    multiple of the true period can win, as in the original script)."""
    st = np.abs(y[1:] - y[:-1]).mean((1, 2))[8:]
    pulse = np.median([st[t - 1 : t + 3].max() / (st[t - 1 : t + 3].min() + 0.05) for t in range(1, len(st) - 3)])
    nb = np.array([(st[t - 1] + st[t + 1]) / 2 for t in range(1, len(st) - 1)])
    held = float((st[1:-1] < 0.25 * nb).mean())
    ratio, period = max(
        (max(st[k::p].mean() for k in range(p)) / (min(st[k::p].mean() for k in range(p)) + 1e-6), p)
        for p in range(2, 9)
    )
    return {
        "frames": len(y),
        "pulse": float(pulse),
        "held": held,
        "period": period,
        "period_ratio": float(ratio),
        "steps": [float(v) for v in st],
    }


def tail_step(y):
    """y: frames at 336x192. The clip's median step and the last six steps as a share of it (frozen end: near 0)."""
    d = np.abs(np.diff(y, axis=0)).mean(axis=(1, 2))
    m = float(np.median(d))
    return {"frames": len(y), "median_step": m, "last_six": [float(x / m) for x in d[-6:]]}


# --- first-frames luma and detail --------------------------------------------------------------------------------
def first_frames(y, pic_y=None, margin=16):
    """Mean luma of frames 0,1,2,4,8,12,24,48,120 (change vs frame 0) and sharpness (variance of the Laplacian,
    `margin` px border left out) of frames 0-4,6,8,12,16,24 as a share of the start picture's (pic_y, the picture's
    luma at the clip's size, full range); without a picture the share is of frame 24's."""
    m = y.mean((1, 2))
    ref = lap(pic_y, margin) if pic_y is not None else lap(y[24], margin)
    return {
        "luma0": float(m[0]),
        "luma_delta": {i: float(m[i] - m[0]) for i in (1, 2, 4, 8, 12, 24, 48, 120) if i < len(y)},
        "soft": {i: lap(y[i], margin) / ref for i in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24) if i < len(y)},
        "soft_of": "pic" if pic_y is not None else "f24",
    }


def still_mask(y):
    """Pixels that stay put: |frame 24 - frame 8| < 3 in a 5x5 mean."""
    return np.abs(box_mean_shifted(y[24]) - box_mean_shifted(y[8])) < 3


def trim(y, margin, box=None, ref=None):
    """Drop the `margin` border; with `box` (x, y, w, h in 1344x768 units) keep that window of the trimmed frames
    (and of `ref`, the picture's luma, the same way)."""
    n, h, w = y.shape
    arrays = [y] + ([ref] if ref is not None else [])
    out = []
    for a in arrays:
        if margin:
            a = a[..., margin:-margin, margin:-margin]
        if box:
            bx, by, bw, bh = box
            bx, bw, by, bh = bx * w // W0, bw * w // W0, by * h // H0, bh * h // H0
            if bx < margin or by < margin:
                raise ValueError("a box inside the %d px margin cannot be measured" % margin)
            a = a[..., by - margin : by - margin + bh, bx - margin : bx - margin + bw]
        out.append(a)
    return out


FRAMES0 = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120)


def picture_offsets(y, pic_y, margin=16, box=None):
    """Detail (variance of the Laplacian) as a share of the picture's and the luma offset on still pixels, per frame.
    y: the clip's Y plane as stored; pic_y: picture luma in the clip's range (picture_luma(.., full_range))."""
    y, pic_y = trim(y, margin, box, pic_y)
    still = still_mask(y)
    p = lap(pic_y)
    fr = [f for f in FRAMES0 if f < len(y)]
    return {
        "frames": fr,
        "still": float(still.mean()),
        "detail": [lap(y[f]) / p for f in fr],
        "luma": [float((y[f] - pic_y)[still].mean()) for f in fr],
    }


# --- still-pixel flicker ------------------------------------------------------------------------------------------
def still_flicker(y, margin=16, box=None):
    """Mean |frame n+1 - frame n| (every 4th n from 24) on the still pixels."""
    y = trim(y, margin, box)[0]
    still = still_mask(y)
    return float(np.mean([np.abs(y[i + 1] - y[i])[still].mean() for i in range(24, len(y) - 1, 4)]))


def window_flicker(y, windows, start=24):
    """Per named window (x, y, w, h): mean |f[t+1]-f[t]| from frame `start`, each frame's mean step removed."""
    out = {}
    for name, win in windows.items():
        ys, xs = window(win, y.shape[2], y.shape[1])
        d = y[start:, ys, xs]
        d = d[1:] - d[:-1]
        out[name] = float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())
    return out


# --- bands, edge, thin lines --------------------------------------------------------------------------------------
def fft_blur(a, r):
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (np.pi * r) ** 2 * (fx**2 + fy**2)), s=a.shape).astype(
        np.float32
    )


def band_vars(f):
    b1, b2, b3 = fft_blur(f, 0.8), fft_blur(f, 1.8), fft_blur(f, 4.0)
    return [float(np.var(f - b1)), float(np.var(b1 - b2)), float(np.var(b2 - b3))]


def bands(y, pic_y, margin=16):
    """Fine detail by band, each frame as a share of the picture's: finest (luma minus 0.8 px blur: hair, pores),
    mid (0.8 minus 1.8 px blur: edges), coarse (1.8 minus 4 px blur). One row per frame in y."""
    y, pic_y = trim(y, margin, None, pic_y)
    p = band_vars(pic_y)
    rows = [band_vars(f) for f in y]
    return {name: [r[i] / p[i] for r in rows] for i, name in enumerate(("finest", "mid", "coarse"))}


def grad(f):
    g = np.zeros_like(f)
    g[1:-1, 1:-1] = np.hypot((f[1:-1, 2:] - f[1:-1, :-2]) / 2, (f[2:, 1:-1] - f[:-2, 1:-1]) / 2)
    return g


def steepness(f):
    """Median unblurred slope across the strongest real edges (top 10% of the blurred gradient where the 7x7
    contrast is at least 30 levels) as a percent of the local contrast: crisp about 50, spread over 6 px about 17."""
    gb, g = grad(box_mean(box_mean(f, 5), 5)), grad(f)
    win = np.lib.stride_tricks.sliding_window_view(np.pad(f, 3, mode="edge"), (7, 7))
    rng = win.max((2, 3)) - win.min((2, 3))
    ok = rng >= 30
    if ok.sum() < 200:
        return float("nan")
    sel = ok & (gb >= np.percentile(gb[ok], 90))
    return 100 * float(np.median(g[sel] / rng[sel]))


def edge_steepness(y, pic_y, margin=16, box=None):
    """steepness() of each frame of y and of the picture: whole frame without the margin, and the box window
    (x, y, w, h in clip pixels, no scaling) when given."""

    def figs(f):
        return [steepness(f[margin:-margin, margin:-margin])] + (
            [steepness(f[box[1] : box[1] + box[3], box[0] : box[0] + box[2]])] if box else []
        )

    rows = [figs(f) for f in y]
    out = {"picture": figs(pic_y)[0], "whole": [r[0] for r in rows]}
    if box:
        out["picture_box"], out["box"] = figs(pic_y)[1], [r[1] for r in rows]
    return out


def band_g(f):
    return nd.gaussian_filter(f, 0.8) - nd.gaussian_filter(f, 2.4)


def best_corr(b, c, win, shift):
    ys, xs = win
    (y0, y1), (x0, x1) = (ys.start, ys.stop), (xs.start, xs.stop)
    h, w = b.shape
    a = b[y0:y1, x0:x1]
    best = -1e9
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            yy, xx = max(0, min(h - (y1 - y0), y0 + dy)), max(0, min(w - (x1 - x0), x0 + dx))
            best = max(best, float((a * c[yy : yy + y1 - y0, xx : xx + x1 - x0]).mean()))
    return best


def thin_lines(y, pic_y, windows, frames=tuple(range(25)) + (120,)):
    """Thin-line detail as a share of the picture's. y, pic_y: gray at 1344x768 (full range). Per window
    (x, y, w, h) the mean over frame pairs of band(t) x band(t+1), band = G(0.8) - G(2.4), frame t+1 matched within
    3 px (a drifting camera is not lost detail; grain and shimmer do not repeat, so they average out), over the
    picture's own; and "lap", the whole-frame Laplacian variance (counts grain), likewise. Frames 0-24: mean
    (f0_24) and f0, f8, f24, f120."""
    wins = {k: window(v, y.shape[2], y.shape[1]) for k, v in windows.items()}
    bands_of = {}
    for i in frames:
        for j in (i, i + 1):
            if j < len(y) and j not in bands_of:
                bands_of[j] = band_g(y[j])
    pb = band_g(pic_y)
    pic = {k: best_corr(pb, pb, w, 0) for k, w in wins.items()}
    pic["lap"] = float(nd.laplace(pic_y)[16:-16, 16:-16].var())
    per = {}
    for i in frames:
        if i + 1 < len(y):
            per[i] = {k: best_corr(bands_of[i], bands_of[i + 1], w, 3) for k, w in wins.items()}
            per[i]["lap"] = float(nd.laplace(y[i])[16:-16, 16:-16].var())
    out = {}
    for k in list(wins) + ["lap"]:
        r = {i: per[i][k] / pic[k] for i in per}
        out[k] = {
            "f0_24": float(np.mean([r[i] for i in range(25) if i in r])),
            "f0": r[0],
            "f8": r[8],
            "f24": r[24],
            "f120": r.get(120, float("nan")),
        }
    return out


# --- clips -> frames -> measure ------------------------------------------------------------------------------------
def load(name, clip, frames=None):
    """(luma frames, clip width, height, full range) read the way measure `name` is defined."""
    w, h, full = probe(clip)
    if name == "cadence":
        size = (w // 2, h // 2)
        return read_luma(clip, f"scale={size[0]}:{size[1]}:flags=area", size), w, h, full
    if name == "tail_step":
        return read_luma(clip, "scale=336:192", (336, 192)), w, h, full
    if name in ("first_frames", "window_flicker"):  # as first.py read them: -pix_fmt gray, range as converted
        return read_luma(clip, None, (w, h)), w, h, full
    if name == "thin_lines":
        return (
            read_luma(clip, "scale=1344:768:out_range=full,format=gray", (W0, H0), ("-frames:v", "122")),
            W0,
            H0,
            True,
        )
    sel = select(frames) if frames else ""
    return read_luma(clip, sel + "extractplanes=y", (w, h)), w, h, full


def run(name, clip, pic=None, margin=16, box=None, windows=None):
    frames = {"bands": (0, 8, 24, 120), "edge_steepness": (8, 24, 120, 200)}.get(name)
    y, w, h, full = load(name, clip, frames)
    pic_y = None
    if pic and name == "thin_lines":  # picture read through the same ffmpeg path as the clip, cover-scaled
        pic_y = read_luma(pic, "scale=-2:768:out_range=full,crop=1344:768,format=gray", (W0, H0), ("-frames:v", "1"))[0]
    elif pic:
        pic_y = picture_luma(pic, w, h, True if name == "first_frames" else full)
    if name == "cadence":
        return cadence(y)
    if name == "tail_step":
        return tail_step(y)
    if name == "first_frames":
        return first_frames(y, pic_y, margin)
    if name == "picture_offsets":
        return picture_offsets(y, pic_y, margin, box)
    if name == "still_flicker":
        return {"flicker": still_flicker(y, margin, box), "frames": len(y)}
    if name == "window_flicker":
        return window_flicker(y, windows)
    if name == "bands":
        return {**bands(y, pic_y, margin), "frames": frames[: len(y)]}
    if name == "edge_steepness":
        return {**edge_steepness(y, pic_y, margin, box), "frames": frames[: len(y)]}
    return thin_lines(y, pic_y, windows)


MEASURES = (
    "cadence",
    "tail_step",
    "first_frames",
    "picture_offsets",
    "still_flicker",
    "window_flicker",
    "bands",
    "edge_steepness",
    "thin_lines",
)


PIC_MEASURES = ("first_frames", "picture_offsets", "bands", "edge_steepness", "thin_lines")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("measure", choices=MEASURES)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--pic", help="start picture (first_frames, picture_offsets, bands, edge_steepness, thin_lines)")
    ap.add_argument("--margin", type=int, default=16, help="border left out of every figure")
    ap.add_argument("--box", help="x,y,w,h window (1344x768 units; edge_steepness: clip pixels)")
    ap.add_argument(
        "--window",
        action="append",
        default=[],
        metavar="NAME=x,y,w,h",
        help="named window in 1344x768 units (window_flicker, thin_lines); repeatable",
    )
    a = ap.parse_args(argv)
    if a.measure in PIC_MEASURES and not a.pic:
        ap.error(f"{a.measure} needs --pic")
    box = tuple(int(v) for v in a.box.split(",")) if a.box else None
    windows = {n: tuple(int(v) for v in b.split(",")) for n, b in (s.split("=") for s in a.window)}
    for clip in a.clips:
        print(json.dumps({"clip": clip, "measure": a.measure, **run(a.measure, clip, a.pic, a.margin, box, windows)}))


if __name__ == "__main__":
    main()

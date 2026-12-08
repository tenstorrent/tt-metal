#!/usr/bin/env python3
"""fit1524.py FIRST_PICTURE LAST_PICTURE CLIP...: luma of frames 0, 8, 24, 120 and the last frame against the anchor picture,
read three ways (task 1524, step 1). FIRST or LAST may be '-' (no such anchor).

  tv      dark.py's / method1124.py's fit: Y as stored (5x5 means) = gain * picture's BT.601 luma + offset on dark.py's
          still pixels, set beside the faithful TV-range copy 0.859 * picture + 16. 'off' is the mean of Y minus that
          copy on still pixels, in stored levels and (divided by 0.859) in full-range grey levels; shadows (picture under
          64) and highlights (picture over 160) apart. Frame 0 also on every pixel.
  naive   the same Y as stored set against the picture with no TV-range mapping: mean of Y minus picture on still pixels.
          A faithful copy reads 16 - 0.141 * picture here: under 0 for a picture brighter than 113.
  rgb     sulphur's lumafit.py (their run 29351): ffmpeg's rgb24 decode, BT.601 luma, every pixel, clip = gain * P + offset
          and the mean difference. ffmpeg's decode undoes the TV range, so a faithful copy reads gain 1, offset 0.
Prints one JSON line per clip after the text rows."""
import json
import math
import subprocess
import sys

import numpy as np
from PIL import Image

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
GAIN, OFF = 219 / 255, 16.0


def cover(img, w, h):  # dark.py's
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a):  # dark.py's 5x5 mean
    k = 5
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((k, 0), (k, 0))), 0), 1)
    return ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)).astype(np.float32)


def luma(a):
    a = a.astype(np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def frames(clip, w, h, idx, fmt):
    sel = "+".join("eq(n\\,%d)" % i for i in idx)
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", clip, "-vf", "select='%s'" % sel, "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", fmt, "-"], capture_output=True, check=True).stdout
    per = w * h * 3 // 2 if fmt == "yuv420p" else w * h * 3
    out = {}
    for k, i in enumerate(sorted(idx)):
        b = np.frombuffer(raw[k * per:(k + 1) * per], np.uint8)
        out[i] = b[: w * h].reshape(h, w).astype(np.float32) if fmt == "yuv420p" else b.reshape(h, w, 3)
    return out


def main():
    first, last, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
    for c in clips:
        s = json.loads(subprocess.run([FFPROBE, "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                       "stream=width,height,color_range,color_space,nb_read_packets", "-of", "json", c],
                                      capture_output=True, text=True, check=True).stdout)["streams"][0]
        w, h, n = int(s["width"]), int(s["height"]), int(s["nb_read_packets"])
        idx = [0, 8, 24, 120, n - 1]
        Y, R = frames(c, w, h, idx, "yuv420p"), frames(c, w, h, idx, "rgb24")
        b = {i: blur(Y[i]) for i in idx}
        still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[120] - b[24]) < 6)
        pics = {}
        for name, p in (("first", first), ("last", last)):
            if p != "-":
                rgb = np.asarray(cover(Image.open(p).convert("RGB"), w, h))
                pics[name] = (blur(luma(rgb)), luma(rgb))
        name = c.split("/")[-1]
        print("%s  frames %d  tags range=%s matrix=%s  still pixels %.0f%%" % (name, n, s.get("color_range"), s.get("color_space"), still.mean() * 100))
        rec = {"clip": name, "frames": n, "still_share": round(float(still.mean()), 3), "rows": {}}
        for i in idx:
            for which in (("last", "first") if i == n - 1 else ("first",)):
                if which not in pics:
                    continue
                x, xr = pics[which]
                masks = [("still", still)] + ([("all", np.ones_like(still))] if i in (0, n - 1) else [])
                for mname, m in masks:
                    g, o = np.polyfit(x[m], b[i][m], 1)
                    d = b[i] - (GAIN * x + OFF)
                    off = float(d[m].mean())
                    sh, hi = m & (x < 64), m & (x > 160)
                    ends = [float(d[q].mean()) if q.sum() >= 100 else float("nan") for q in (sh, hi)]
                    naive = float((b[i] - x)[m].mean())
                    faithful_naive = float((GAIN * x + OFF - x)[m].mean())
                    L = luma(R[i])
                    gr, orr = np.polyfit(xr.ravel()[::7], L.ravel()[::7], 1)
                    dr = float(L.mean() - xr.mean())
                    key = "f%d~%s/%s" % (i, which, mname)
                    rec["rows"][key] = {"tv_gain": round(float(g), 3), "tv_offset": round(float(o), 1), "tv_off_stored": round(off, 2),
                                        "tv_off_full": round(off / GAIN, 2), "shadows": round(ends[0], 2), "highlights": round(ends[1], 2),
                                        "naive_diff": round(naive, 2), "naive_faithful_would_read": round(faithful_naive, 2),
                                        "rgb_gain": round(float(gr), 3), "rgb_offset": round(float(orr), 1), "rgb_mean_diff": round(dr, 2),
                                        "picture_mean": round(float(x[m].mean()), 1)}
                    print("  f%-3d vs %-5s on %-5s | tv: Y = %.3f*P %+5.1f (faithful 0.859*P +16.0), off %+6.2f stored = %+6.2f full, shadows %+6.2f highlights %+6.2f"
                          " | naive Y-P %+6.2f (a faithful copy reads %+5.2f) | rgb all pixels: L = %.3f*P %+5.1f, mean %+6.2f"
                          % (i, which, mname, g, o, off, off / GAIN, ends[0], ends[1], naive, faithful_naive, gr, orr, dr))
        print("JSON " + json.dumps(rec))


if __name__ == "__main__":
    main()

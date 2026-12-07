#!/usr/bin/env python3
"""more1420.py OUT.json REF_FRAMES_DIR NAME=CLIP.yuv ...: supplementary reads from the lossless sources (no x264), task 1420.
The reference's PNG frames go through ffmpeg (swscale) to yuv420p as in its encode; a twin's .yuv is the tree's own
export (107 x 1344x768 yuv420p). Luma only.
 static: first.py's sign-text (1150,300,192) and leaves (0,270,192) flicker, frames 24..last, 4 digits, with the
         per-frame series' median, its largest value and where it is.
 psnr:   luma PSNR of each twin against the reference per frame (mean, lowest, frames 0/8/24/96), and of the first
         twin against the others (how far our own arms are from each other)."""
import json, subprocess, sys
import numpy as np
W, H, N = 1344, 768, 107
out, ref_dir, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
fs = W * H * 3 // 2
clips = {"ref": np.frombuffer(raw, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W)}
for name, path in pairs:
    clips[name] = np.fromfile(path, np.uint8).reshape(-1, fs)[:, :W * H].reshape(-1, H, W)
res = {"frames": {k: int(len(v)) for k, v in clips.items()}, "static": {}, "psnr": {}}
for name, y in clips.items():
    row = {}
    for key, (x0, y0, S) in (("text", (1150, 300, 192)), ("leaves", (0, 270, 192))):
        win = y[24:, y0:y0 + S, x0:x0 + S].astype(np.float32)
        d = win[1:] - win[:-1]
        d = np.abs(d - d.mean((1, 2), keepdims=True)).mean((1, 2))
        row[key] = {"mean": round(float(d.mean()), 4), "median": round(float(np.median(d)), 4), "max": round(float(d.max()), 4),
                    "max_at_frame": int(d.argmax()) + 25, "series": [round(float(v), 3) for v in d]}
    res["static"][name] = row
    print("STATIC %-4s text %.4f (median %.4f, max %.3f at %d)  leaves %.4f (median %.4f, max %.3f at %d)" % (
        name, row["text"]["mean"], row["text"]["median"], row["text"]["max"], row["text"]["max_at_frame"],
        row["leaves"]["mean"], row["leaves"]["median"], row["leaves"]["max"], row["leaves"]["max_at_frame"]))
def psnr(a, b):
    e = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean((1, 2))
    return 10 * np.log10(255.0 ** 2 / np.maximum(e, 1e-9))
names = [n for n, _ in pairs]
for a, b in [("ref", n) for n in names] + [(names[0], n) for n in names[1:]]:
    n = min(len(clips[a]), len(clips[b])); p = psnr(clips[a][:n], clips[b][:n])
    res["psnr"][a + ":" + b] = {"mean": round(float(p.mean()), 2), "min": round(float(p.min()), 2), "min_at_frame": int(p.argmin()),
                                "f0": round(float(p[0]), 2), "f8": round(float(p[8]), 2), "f24": round(float(p[24]), 2), "f96": round(float(p[96]), 2),
                                "series": [round(float(v), 2) for v in p]}
    r = res["psnr"][a + ":" + b]
    print("PSNR %-4s vs %-4s mean %.2f dB  lowest %.2f at frame %d  f0 %.2f f8 %.2f f24 %.2f f96 %.2f" % (
        a, b, r["mean"], r["min"], r["min_at_frame"], r["f0"], r["f8"], r["f24"], r["f96"]))
json.dump(res, open(out, "w"))

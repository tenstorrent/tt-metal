#!/usr/bin/env python
"""look1124.py [--picture START_PICTURE] [--out DIR] NAME=SOURCE ...: the first readings of a clip of task 1124.

SOURCE is a folder of lossless RGB frames (0000.png ..., a CPU reference) or a device twin's <name>.json record
(its lossless yuv420p frames lie beside it as <name>.yuv). Per clip, into DIR/NAME.lossless.mkv and DIR/NAME.mp4
(the served stream recipe: x264 veryfast crf 17, no sharpen), then on both:
  soft   variance of the Laplacian of the luma, frames 0-12 as a share of frame 24, and its plain value at frames 24
         and 120: the measure of /home/smarton/chat-run/first.py (its lap(), on ffmpeg's gray frames), which is also
         run unchanged on both clips.
  dark   /home/smarton/chat-run/dark.py unchanged (frame 0 against the start picture, later frames against frame 0).
  rgb    start-frame references only: frame 0's luma straight from the PNG (no export, no range conversion) fitted
         against the start picture's, 5x5 means as dark.py: a faithful copy reads 1.000 * picture + 0.0.
  method the standing model accuracy method's forms (method1124.py): sharpness of frames 0-24 as a share of frame 24 and
         of the start picture's own, luma fits of frames 0, 8, 24, 120 against the picture, the mean luma curve, the
         static windows.
Run with -I from a folder that holds no downloaded tree.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from method1124 import X264, lines, method  # noqa: E402

CHAT = Path("/home/smarton/chat-run")  # read only
ap = argparse.ArgumentParser()
ap.add_argument("--picture")
ap.add_argument("--out", required=True)
ap.add_argument("items", nargs="+")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def ff(*args):
    subprocess.run(["/usr/bin/ffmpeg", "-y", "-v", "error", *args], check=True)


def gray(clip, w, h):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def lap(f):  # first.py's
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def blur(x):  # dark.py's 5x5 mean
    k = 5
    c = np.cumsum(np.cumsum(np.pad(x, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def chat(script, *args):
    r = subprocess.run([sys.executable, "-I", str(CHAT / script), *map(str, args)], capture_output=True, text=True, cwd=str(out))
    return (r.stdout + (("\n[stderr] " + r.stderr[-400:]) if r.returncode else "")).rstrip()


rows = []
for item in a.items:
    name, src = item.split("=", 1)
    src = Path(src)
    lossless, served = out / f"{name}.lossless.mkv", out / f"{name}.mp4"
    if src.is_dir():
        from PIL import Image

        w, h = Image.open(src / "0000.png").size
        feed = ["-framerate", "24", "-i", str(src / "%04d.png")]
        exact = ["-c:v", "libx264rgb", "-preset", "veryfast", "-crf", "0"]
    else:
        rec = json.loads(src.read_text())
        w, h = map(int, rec["size"].split("x"))
        feed = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-framerate", "24", "-i", str(src.with_suffix(".yuv"))]
        exact = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "0", "-pix_fmt", "yuv420p"]
    if not lossless.exists():
        ff(*feed, *exact, str(lossless))
    if not served.exists():
        ff(*feed, *X264, str(served))
    row = {"name": name, "source": str(src), "size": f"{w}x{h}"}
    print(f"== {name} ({w}x{h}, {src})")
    for kind, clip, codec in (("lossless", lossless, exact), ("served recipe", served, X264)):
        y = gray(clip, w, h)
        ref = lap(y[24])
        last = 120 if len(y) > 120 else len(y) - 1
        share = [round(lap(y[i]) / ref, 3) for i in range(13)]
        row[kind] = {"frames": len(y), "share_of_f24": share, "lap_f24": round(ref, 1), f"lap_f{last}": round(lap(y[last]), 1),
                     "lap_f0": round(lap(y[0]), 1)}
        print(f"  soft [{kind}] frames 0-12 / frame 24: " + " ".join(f"{s:.2f}" for s in share)
              + f" | plain value f0 {lap(y[0]):.0f}, f24 {ref:.0f}, f{last} {lap(y[last]):.0f} ({len(y)} frames)")
        print("  first.py: " + chat("first.py", clip))
        if a.picture:
            print("  dark.py [" + kind + "]:\n    " + chat("dark.py", a.picture, clip).replace("\n", "\n    "))
        row[kind]["method"] = method(clip, a.picture, codec, still_camera=bool(a.picture))
        print(f"  method [{kind}]:\n    " + "\n    ".join(lines(row[kind]["method"])))
    if a.picture and src.is_dir():
        from PIL import Image

        def luma(img, m):
            v = np.asarray(img.convert("RGB"), dtype=np.float32)
            return blur(v @ np.array(m, dtype=np.float32))

        pic = Image.open(a.picture)
        f0 = Image.open(src / "0000.png")
        if pic.size != f0.size:
            print(f"  rgb: picture {pic.size} is not the frame size {f0.size}: resized with LANCZOS")
            pic = pic.resize(f0.size, Image.LANCZOS)
        fits = {}
        for tag, m in (("601", (0.299, 0.587, 0.114)), ("709", (0.2126, 0.7152, 0.0722))):
            x, yv = luma(pic, m), luma(f0, m)
            s, b = np.polyfit(x.ravel(), yv.ravel(), 1)
            fits[tag] = [round(float(s), 4), round(float(b), 2), round(float(x.mean()), 2), round(float(yv.mean()), 2)]
        row["rgb_frame0_vs_picture"] = fits
        print("  rgb (PNG frame 0 against the picture, full range, faithful = 1.000 * picture + 0.0): "
              + "; ".join(f"{t}: Y0 = {v[0]:.3f} * pic {v[1]:+.1f} (means {v[2]:.1f} -> {v[3]:.1f})" for t, v in fits.items()))
    rows.append(row)
with open(out / "look1124.jsonl", "a") as fh:
    for row in rows:
        fh.write(json.dumps(row) + "\n")

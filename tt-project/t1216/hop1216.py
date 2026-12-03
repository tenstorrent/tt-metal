#!/usr/bin/env python3
"""hop1216.py <out folder> <result folder>: where a hop of task #1216's chain loses brightness (CPU only).

luma1216.py's trace shows the mean grey level falling at each hop in two places: between the lossless last frame and
the frame the client decodes from the served export, and between the start picture and the first rendered frame.
This splits the first into the encode (x264), ffmpeg's yuv -> RGB conversion and the measure itself, and fits the
second as gain and offset. Per clip:
  y242       Y of the lossless last frame, full range
  L exact    PIL "L" of that frame through the exact BT.601 limited inverse (the measure: Y against "L")
  L ffmpeg   PIL "L" of that frame converted by ffmpeg (no encode)
  L ff acc   the same with ffmpeg's exact conversion (scale flags accurate_rnd+full_chroma_int)
  y served   Y of the served export's last frame, full range (the encode)
  L served   PIL "L" of the served export's last frame decoded by ffmpeg = the frame fed back (<name>.last.png)
  gain, off  least-squares fit  L(frame 0, lossless, exact inverse) = gain * L(start picture) + off
Further arguments: stems of other kept clips (<folder>/<name>, with .yuv and .start.png) for the start-picture fit only.
-> hop-rows.txt, hop-rows.json. Run through harness/bin/fasth3-cpu with python -I.
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H, N = 1344, 768, 243
FB = W * H * 3 // 2


def exact_rgb(f):  # drive_t1216.py last_frame_rgb's maths
    q = H // 4
    y = (f[:H].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[H + i * q:H + (i + 1) * q].reshape(H // 2, W // 2)).resize((W, H), Image.BILINEAR),
                        np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))


def lum(im):
    return np.asarray(im.convert("L"), np.float32)


def yfull(f):
    return (float(f[:H].mean(dtype=np.float64)) - 16) * 255 / 219


def ffmpeg(args, data=None):
    return subprocess.run(["ffmpeg", "-v", "error", *args], input=data, stdout=subprocess.PIPE, check=True).stdout


def main():
    root, res = Path(sys.argv[1]), Path(sys.argv[2])
    stems = sorted((str(j)[:-5] for j in root.glob("*-k[1-8].json")), key=lambda s: int(s[-1]))
    rows = {}
    for s in stems:
        v = np.memmap(s + ".yuv", dtype=np.uint8, mode="r").reshape(N, H * 3 // 2, W)
        last, f0 = np.array(v[N - 1]), np.array(v[0])
        png = ffmpeg(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-colorspace", "smpte170m", "-color_range", "tv",
                      "-i", "-", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"], last.tobytes())
        acc = ffmpeg(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-colorspace", "smpte170m", "-color_range", "tv",
                      "-i", "-", "-vf", "scale=flags=accurate_rnd+full_chroma_int,format=rgb24", "-frames:v", "1", "-f", "image2pipe",
                      "-c:v", "png", "-"], last.tobytes())
        sv = ffmpeg(["-i", s + ".served.mp4", "-vf", f"select=eq(n\\,{N - 1})", "-vsync", "0", "-frames:v", "1", "-f", "rawvideo",
                     "-pix_fmt", "yuv420p", "-"])
        sv = np.frombuffer(sv, np.uint8).reshape(H * 3 // 2, W)
        a, b = lum(Image.open(s + ".start.png").convert("RGB")).ravel(), lum(exact_rgb(f0)).ravel()
        gain, off = np.polyfit(a.astype(np.float64), b.astype(np.float64), 1)
        rows[f"clip{s[-1]}"] = {
            "y242": round(yfull(last), 2), "L_exact": round(float(lum(exact_rgb(last)).mean()), 2),
            "L_ffmpeg": round(float(lum(Image.open(io.BytesIO(png)).convert("RGB")).mean()), 2),
            "L_ff_acc": round(float(lum(Image.open(io.BytesIO(acc)).convert("RGB")).mean()), 2),
            "y_served": round(yfull(sv), 2), "L_served_exact": round(float(lum(exact_rgb(sv)).mean()), 2),
            "L_served": round(float(lum(Image.open(s + ".last.png").convert("RGB")).mean()), 2),
            "start_L": round(float(a.mean()), 2), "f0_L_exact": round(float(b.mean()), 2), "gain": round(float(gain), 4),
            "off": round(float(off), 2)}
    cols = ("y242", "L_exact", "L_ffmpeg", "L_ff_acc", "y_served", "L_served_exact", "L_served", "start_L", "f0_L_exact", "gain", "off")
    t = ["Where a hop loses brightness (mean grey level, full range; see hop1216.py for each column).",
         f"{'clip':<6}" + "".join(f"{c:>15}" for c in cols)]
    for c, r in rows.items():
        t.append(f"{c[4:]:<6}" + "".join(f"{r[k]:15.4f}" if k == "gain" else f"{r[k]:15.2f}" for k in cols))
    for s in sys.argv[3:]:
        f0 = np.array(np.memmap(s + ".yuv", dtype=np.uint8, mode="r")[:FB]).reshape(H * 3 // 2, W)
        a, b = lum(Image.open(s + ".start.png").convert("RGB")).ravel(), lum(exact_rgb(f0)).ravel()
        gain, off = np.polyfit(a.astype(np.float64), b.astype(np.float64), 1)
        rows[Path(s).name] = {"start_L": round(float(a.mean()), 2), "f0_L_exact": round(float(b.mean()), 2),
                              "gain": round(float(gain), 4), "off": round(float(off), 2)}
        t.append(f"{Path(s).name}: start picture {a.mean():.2f}, frame 0 {b.mean():.2f}, gain {gain:.4f}, offset {off:.2f}")
    json.dump(rows, open(res / "hop-rows.json", "w"), indent=1)
    open(res / "hop-rows.txt", "w").write("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main()

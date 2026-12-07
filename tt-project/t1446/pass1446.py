#!/usr/bin/env python3
"""task 1446: the first pass of a device twin against the CPU reference: luma PSNR and PCC a frame, 1344x768, 107 frames.
  pass1446.py OUT.json REF NAME=PATH ...
REF: a folder of PNG frames (%04d.png) or a clip. PATH: a .yuv (yuv420p as the tree wrote it) or a clip. Folders and
clips are decoded by ffmpeg to yuv420p; only the Y plane is read. One line a name; the same numbers in OUT.json.
A first pass only: the rule's rows (detail, flicker, luma) and the look decide. Run with python -I.
"""
import json
import os
import subprocess
import sys

import numpy as np

W, H = 1344, 768
FS = W * H * 3 // 2
AT = (0, 8, 24, 96)


def luma(path):
    if path.endswith(".yuv"):
        return np.fromfile(path, np.uint8).reshape(-1, FS)[:, : W * H].reshape(-1, H, W), "yuv"
    src = ["-framerate", "24", "-i", path + "/%04d.png"] if os.path.isdir(path) else ["-i", path]
    kind = "png" if os.path.isdir(path) else "mp4"
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", *src, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, FS)[:, : W * H].reshape(-1, H, W), kind


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def pcc(a, b):
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 1.0


out, ref_path = sys.argv[1], sys.argv[2]
ref, ref_kind = luma(ref_path)
res = {"ref": ref_path, "ref_source": ref_kind, "ref_frames": int(ref.shape[0]), "pairs": {}}
for arg in sys.argv[3:]:
    name, path = arg.split("=", 1)
    clip, kind = luma(path)
    n = min(len(ref), len(clip))
    p = [psnr(ref[i], clip[i]) for i in range(n)]
    c = [pcc(ref[i], clip[i]) for i in range(n)]
    low = int(np.argmin(p))
    row = {"path": path, "source": kind, "frames": int(clip.shape[0]), "psnr_mean": float(np.mean(p)), "pcc_mean": float(np.mean(c)),
           "psnr_low": p[low], "psnr_low_frame": low, "pcc_low": float(min(c)), "pcc_low_frame": int(np.argmin(c)),
           "psnr_at": {str(i): p[i] for i in AT if i < n}, "pcc_at": {str(i): c[i] for i in AT if i < n}}
    res["pairs"][name] = row
    at = " ".join(f"f{i} {p[i]:.2f}/{c[i]:.4f}" for i in AT if i < n)
    print(f"PASS1 {name} vs ref ({kind} vs {ref_kind}, {n} frames): luma PSNR dB / PCC mean {row['psnr_mean']:.2f}/{row['pcc_mean']:.4f} "
          f"lowest {p[low]:.2f} at frame {low}; {at}")
with open(out + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
os.replace(out + ".tmp", out)

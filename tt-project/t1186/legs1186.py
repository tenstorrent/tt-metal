#!/usr/bin/env python3
"""legs1186.py CLIP_A CLIP_B [SHEET.jpg]: two legs of one start noise, frame by frame (task #1140's legs1140.py, copied for task #1186).
Prints the luma PSNR and the mean absolute difference (grey levels) of A against B on frames 0, 8, 24, 60, 120, 180 and the
last, the lowest and the median over the clip, and the mean luma of each. With SHEET.jpg: rows of A, B and |A - B| x 8 on
frames 8, 60, 120, 180, 240, each 448 wide. Two legs of one noise are expected to show the same scene; fine texture differs,
and frames drift apart over the clip. A number here is no verdict: the sheet says whether it is the same scene."""
import subprocess, sys, json
import numpy as np
from PIL import Image

def frames(c, pix, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         capture_output=True).stdout
    ch = 3 if pix == "rgb24" else 1
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, ch)

a, b = sys.argv[1], sys.argv[2]
W, H = 448, 256
A, B = frames(a, "gray", W, H)[..., 0].astype(np.float32), frames(b, "gray", W, H)[..., 0].astype(np.float32)
n = min(len(A), len(B))
d = A[:n] - B[:n]
mse = (d * d).mean((1, 2))
psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-6))
mad = np.abs(d).mean((1, 2))
idx = [i for i in (0, 8, 24, 60, 120, 180) if i < n] + [n - 1]
print(f"{a.split('/')[-1]} against {b.split('/')[-1]}: {n} frames, read at {W}x{H}")
print("  PSNR dB: " + " ".join(f"f{i}:{psnr[i]:.1f}" for i in idx) + f" | lowest {psnr.min():.1f} (f{int(psnr.argmin())}) median {np.median(psnr):.1f}")
print("  mean |A-B|: " + " ".join(f"f{i}:{mad[i]:.1f}" for i in idx))
print("  mean luma A/B: " + " ".join(f"f{i}:{A[i].mean():.1f}/{B[i].mean():.1f}" for i in idx))
if len(sys.argv) > 3:
    pick = [i for i in (8, 60, 120, 180, 240) if i < n]
    CA, CB = frames(a, "rgb24", W, H), frames(b, "rgb24", W, H)
    sheet = Image.new("RGB", (W * len(pick), H * 3))
    for k, i in enumerate(pick):
        sheet.paste(Image.fromarray(CA[i]), (W * k, 0)); sheet.paste(Image.fromarray(CB[i]), (W * k, H))
        diff = np.clip(np.abs(CA[i].astype(np.int16) - CB[i].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(diff), (W * k, 2 * H))
    sheet.save(sys.argv[3], quality=88)
    print("  sheet (rows: A, B, |A-B| x 8; frames " + ", ".join(map(str, pick)) + "):", sys.argv[3])

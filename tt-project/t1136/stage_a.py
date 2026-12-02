#!/usr/bin/env python3
"""Stage (a): the export step alone. The start picture, cover-cropped to 1344x768, as a 25-frame still:
a1  converted to BT.601 TV-range yuv420p on the CPU in float (round to nearest), then the served x264 recipe;
a2  handed to ffmpeg as rgb24, so swscale converts, same recipe;
a0  the CPU conversion itself, never encoded (the measure's floor).
Usage: stage_a.py PICTURE OUTDIR"""
import subprocess, sys
import numpy as np
from PIL import Image
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit1136 as F

RECIPE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-threads", "4"]


def rgb_to_yuv420_bt601_tv(rgb):
    """uint8 RGB (H, W, 3) -> planar yuv420p bytes, BT.601 limited range, float math, round to nearest, 2x2 chroma mean."""
    r, g, b = (rgb[..., i].astype(np.float64) / 255.0 for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb, cr = (b - y) / 1.772, (r - y) / 1.402
    Y = np.clip(np.rint(16 + 219 * y), 0, 255).astype(np.uint8)
    sub = lambda c: np.clip(np.rint(128 + 224 * c.reshape(c.shape[0] // 2, 2, c.shape[1] // 2, 2).mean((1, 3))), 0, 255).astype(np.uint8)
    return Y, sub(cb), sub(cr)


if __name__ == "__main__":
    pic, out = sys.argv[1:3]
    W, H, N = 1344, 768, 25
    rgb = np.asarray(F.cover(Image.open(pic).convert("RGB"), W, H))
    p = F.luma601(rgb)
    Y, U, V = rgb_to_yuv420_bt601_tv(rgb)
    print(F.row("a0 CPU BT.601 TV, not encoded", F.fits(p, Y.astype(np.float32))))
    frame = Y.tobytes() + U.tobytes() + V.tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                    *RECIPE, f"{out}/a1.mp4"], input=frame * N, check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                    *RECIPE, f"{out}/a2.mp4"], input=rgb.tobytes() * N, check=True)
    for name, label in (("a1", "a1 CPU YUV + served x264"), ("a2", "a2 rgb24 -> ffmpeg (swscale) + x264")):
        for i, y in F.clip_luma(f"{out}/{name}.mp4", [0, 8, 24]).items():
            print(F.row(f"{label} f{i}", F.fits(p, y)))

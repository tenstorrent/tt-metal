#!/usr/bin/env python3
"""ffmap1420.py OUT.png REF_FRAMES_DIR NAME=CLIP.yuv ...: where the frame-to-frame change of a clip sits (mean |frame step| of luma per
pixel, frames 24-106, x16, with RULE-1420.txt's fur window drawn in), and the fur-flicker figure on each clip's own still mask over
frames 24-106 and over 80-106, from the lossless sources; task 1420, for main's fur-flicker reading on seed 43."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
W, H = 1344, 768
fs = W * H * 3 // 2
out, ref_dir, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
clips = {"ref": np.frombuffer(raw, np.uint8).reshape(-1, fs)}
for n, p in pairs:
    clips[n] = np.memmap(p, np.uint8, "r").reshape(-1, fs)
X0, Y0, X1, Y1 = 0, 200, 640, 720
def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
sheet = Image.new("L", ((X1 - X0) * len(clips), Y1 - Y0))
for i, (k, c) in enumerate(clips.items()):
    Y = c[:107, :W * H].reshape(-1, H, W).astype(np.float32)
    m = np.mean([np.abs(Y[t + 1] - Y[t]) for t in range(24, 106)], 0)
    bx = Y[:, 330:570, 100:420]
    still = np.abs(blur(bx[24]) - blur(bx[8])) < 3
    d = np.mean([np.abs(bx[t + 1] - bx[t])[2:-2, 2:-2][still].mean() for t in range(24, 106)])
    late = np.mean([np.abs(bx[t + 1] - bx[t])[2:-2, 2:-2][still].mean() for t in range(80, 106)])
    print("%-4s still %.0f%% | mean |frame step| on its still mask, frames 24-106: %.2f, frames 80-106: %.2f | whole window: %.2f, %.2f" % (
        k, 100 * still.mean(), d, late, np.mean([np.abs(bx[t + 1] - bx[t]).mean() for t in range(24, 106)]),
        np.mean([np.abs(bx[t + 1] - bx[t]).mean() for t in range(80, 106)])))
    im = Image.fromarray(np.clip(m[Y0:Y1, X0:X1] * 16, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.rectangle((100 - X0, 330 - Y0, 420 - X0, 570 - Y0), outline=255)
    dr.text((6, 4), "%s mean |frame step| x16, frames 24-106" % k, fill=255)
    sheet.paste(im, ((X1 - X0) * i, 0))
sheet.save(out)

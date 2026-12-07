#!/usr/bin/env python3
"""tiles1420.py OUT.png REF_FRAMES_DIR NAME=CLIP.yuv ...: where in RULE-1420.txt's fixed window (BOX=100,330,320,240) a twin's
late-clip fur detail differs from the reference's, task 1420. The window is cut into 4 x 3 tiles of 80 x 80; per tile the mean
square of the Laplacian of luma (its mean over the window is, to under 1%, the window's Laplacian variance), mean over frames
80-106, lossless sources as dcurve1420.py. Printed: each tile's share of the reference's window total, then per twin the tile's
twin / reference and what the tile adds to the window's gap (in % of the reference's total). OUT.png: the window of frame 96
at 2x with the tile grid, reference | each twin, for the look."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
W, H = 1344, 768
X0, Y0, BW, BH, TS = 100, 330, 320, 240, 80
LO, HI = 80, 106
out_png, ref_dir, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
fs = W * H * 3 // 2
def tiles(c):
    acc = np.zeros((BH // TS, BW // TS))
    fr = range(LO, min(HI, len(c) - 1) + 1)
    for t in fr:
        f = c[t, :W * H].reshape(H, W)[Y0 - 1:Y0 + BH + 1, X0 - 1:X0 + BW + 1].astype(np.float32)
        l2 = (-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]) ** 2
        acc += l2.reshape(BH // TS, TS, BW // TS, TS).mean((1, 3))
    return acc / len(fr)
def rgb(c, t):
    f = c[t]
    y = (f[:W * H].reshape(H, W).astype(np.float32) - 16) * 255 / 219
    u = f[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = f[W * H * 5 // 4:].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    return np.clip(np.stack([y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u], -1), 0, 255).astype(np.uint8)
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
clips = {"ref": np.frombuffer(raw, np.uint8).reshape(-1, fs)}
for name, path in pairs:
    clips[name] = np.memmap(path, np.uint8, "r").reshape(-1, fs)
ref = tiles(clips["ref"])
tot = ref.sum()
fmt = lambda a, f: "\n".join("    " + "  ".join(f % v for v in row) for row in a)
print("tiles of 80 x 80, rows top to bottom, columns left to right; frames %d-%d" % (LO, HI))
print("reference: each tile's share of the window's total (%):\n" + fmt(100 * ref / tot, "%5.1f"))
for name, _ in pairs:
    t = tiles(clips[name])
    print("%s: window total %.3f of the reference's\n  tile twin / reference:\n%s\n  what the tile adds to the gap (%% of the reference's total):\n%s"
          % (name, t.sum() / tot, fmt(t / ref, "%5.2f"), fmt(100 * (t - ref) / tot, "%+5.1f")))
sheet = Image.new("RGB", (2 * BW * len(clips), 2 * BH))
for i, (k, c) in enumerate(clips.items()):
    im = Image.fromarray(rgb(c, 96)[Y0:Y0 + BH, X0:X0 + BW]).resize((2 * BW, 2 * BH), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for x in range(2 * TS, 2 * BW, 2 * TS):
        d.line((x, 0, x, 2 * BH), fill=(255, 255, 0))
    for y in range(2 * TS, 2 * BH, 2 * TS):
        d.line((0, y, 2 * BW, y), fill=(255, 255, 0))
    d.text((6, 4), "%s frame 96" % k, fill=(255, 255, 0))
    sheet.paste(im, (2 * BW * i, 0))
sheet.save(out_png)

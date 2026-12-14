#!/usr/bin/env python3
"""look1801.py OUTDIR NAME TWIN.mp4 ARM.mp4   (task 1801, the look of rule line 5 at full size)
For frames 8, 60, 120, 180, 240 (0-based) writes OUTDIR/NAME-f<frame>-L.jpg and -R.jpg: the left (right) half of the
twin's frame beside the same half of the arm's, uncut pixels (no scaling), twin on the left.
Run with python -I under fasth3-cpu."""
import subprocess
import sys

from PIL import Image

out, name, twin, arm = sys.argv[1:5]
IDX = [8, 60, 120, 180, 240]
W, H = 1344, 768


def frames(c):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "4",
            "-i",
            c,
            "-vf",
            "select='" + "+".join("eq(n\\,%d)" % i for i in IDX) + "'",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
    ).stdout
    fs = W * H * 3
    assert len(raw) == fs * len(IDX), "%s: got %d bytes, want %d frames of %dx%d" % (c, len(raw), len(IDX), W, H)
    return [Image.frombytes("RGB", (W, H), raw[k * fs : (k + 1) * fs]) for k in range(len(IDX))]


a, b = frames(twin), frames(arm)
for k, n in enumerate(IDX):
    for side, x0 in (("L", 0), ("R", W // 2)):
        im = Image.new("RGB", (W, H))
        im.paste(a[k].crop((x0, 0, x0 + W // 2, H)), (0, 0))
        im.paste(b[k].crop((x0, 0, x0 + W // 2, H)), (W // 2, 0))
        im.save("%s/%s-f%03d-%s.jpg" % (out, name, n, side), quality=92)
print("LOOK-CUT", name)

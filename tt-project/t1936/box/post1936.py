#!/usr/bin/env python3
"""t1936, box side (the f302 lane): the files of one raw clip that go home, made by the driver's job as a subprocess
at nice 19. Staged flat in one folder with export1936.py, export1927.py and export1923.py.

  post1936.py <name> <frames.npy> <outdir>

Writes <name>-u00.mp4 and <name>-k25.mp4 (export1936.export: numpy hqdn3d, the rounding kernel at 0.25 for k25, libx264
veryfast crf 17 with the serving tags) and <name>-rawwin.mp4: the raw frames, lossless (libx264 qp 0, the same tags),
with everything outside the measure windows flat grey. A measure on a window reads the raw pixels bit for bit, and the
file stays small enough for the copy queue (a whole raw clip is 376 MB). Windows (x, y, w, h), each kept with a margin
of 8 px and rounded outward to even pixels: the owner's agent's four (shim.py: sweater, mouth, wall, hair) and this
task's three (knit, mouth, the wall patch of measure1923). Chroma is kept inside the same windows (the teeth mask reads
colour). The margin covers shim.py's 5x5 box blur, which pads inside its own crop anyway.
"""
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export1923 as e3  # noqa: E402

H, W = 768, 1344
MARGIN = 8
WIN = {
    "shim-sweater": (400, 470, 200, 130),
    "shim-mouth": (590, 250, 180, 120),
    "shim-wall": (980, 120, 200, 130),
    "shim-hair": (470, 330, 110, 130),
    "knit": (416, 548, 160, 112),
    "mouth": (608, 280, 160, 80),
    "patch": (1024, 120, 128, 128),
}


def mask():
    """True where a pixel is kept, in the planar layout of a frame (H luma rows, then U and V at half size)."""
    y = np.zeros((H, W), bool)
    for x0, y0, w, h in WIN.values():
        xa, ya = max(0, (x0 - MARGIN) // 2 * 2), max(0, (y0 - MARGIN) // 2 * 2)
        xb, yb = min(W, -(-(x0 + w + MARGIN) // 2) * 2), min(H, -(-(y0 + h + MARGIN) // 2) * 2)
        y[ya:yb, xa:xb] = True
    c = y[::2, ::2].reshape(H // 4, W)
    return np.concatenate([y, c, c])


def rawwin(name, src, outdir):
    import av

    frames = np.load(src, mmap_mode="r")
    assert frames.shape[1:] == (H * 3 // 2, W) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
    keep = mask()
    out = os.path.join(outdir, f"{name}-rawwin.mp4")
    t0 = time.perf_counter()
    c = av.open(out + ".tmp.mp4", "w")
    st = c.add_stream("libx264", rate=24, options={"preset": "veryfast", "qp": "0", "x264-params": e3.X264})
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.codec_context.thread_count = 4
    for i in range(frames.shape[0]):
        fr = av.VideoFrame.from_ndarray(np.where(keep, frames[i], np.uint8(128)), format="yuv420p")
        fr.pts = i
        fr.time_base = Fraction(1, 24)
        for p in st.encode(fr):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    os.replace(out + ".tmp.mp4", out)
    row = {"clip": name, "file": os.path.basename(out), "bytes": os.path.getsize(out), "rawwin_s": round(time.perf_counter() - t0, 1)}
    print("T1936 RAWWIN " + json.dumps(row), flush=True)


if __name__ == "__main__":
    name, src, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    if not os.path.exists(os.path.join(outdir, f"{name}-rawwin.mp4")):
        rawwin(name, src, outdir)
    import export1936

    if not all(os.path.exists(os.path.join(outdir, f"{name}-{v}.mp4")) for v in export1936.VARIANTS):
        export1936.export(name, src, outdir)
    Path(outdir, f"post-{name}.ok").write_text("u00, k25 and rawwin exist\n")
    print("T1936 POST DONE " + name, flush=True)

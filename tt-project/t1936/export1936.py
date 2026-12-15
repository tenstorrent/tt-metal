# Task 1936 export (project host, CPU, under fasth3-cpu): task 1927's export chain unchanged (numpy hqdn3d checked bit
# for bit against ffmpeg, libx264 veryfast crf 17 with the serving worker's x264-params), two variants only, each from
# the same first-generation frames:  u00 none (hqdn3d only)   k25 the rounding 5x5 kernel at 0.25 (as served today).
# No other sharpen strength is made here (message id 6288).
#   export1936.py <out dir> <name>=<frames.npy>...      writes <name>-u00.mp4 and <name>-k25.mp4; skips what exists
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1923", "box"))
sys.path.insert(0, os.path.join(HERE, "..", "t1927", "box"))
import export1927 as e

VARIANTS = {k: e.VARIANTS[k] for k in ("u00", "k25")}


def export(name, src, outdir):
    import av

    frames = np.load(src, mmap_mode="r")
    assert frames.shape[1:] == (e.H * 3 // 2, e.W) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
    t0 = time.perf_counter()
    outs = []
    for v, spec in VARIANTS.items():
        path = os.path.join(outdir, f"{name}-{v}.mp4")
        c = av.open(path + ".tmp.mp4", "w")
        st = c.add_stream("libx264", rate=24, options={"preset": "veryfast", "crf": "17", "x264-params": e.X264})
        st.width, st.height, st.pix_fmt = e.W, e.H, "yuv420p"
        st.codec_context.thread_count = 4
        outs.append((path, c, st, e.graph(spec) if spec else None))
    dn = e.Hqdn3d()
    for i in range(frames.shape[0]):
        y = dn(np.ascontiguousarray(frames[i]))
        for path, c, st, g in outs:
            fr = av.VideoFrame.from_ndarray(y, format="yuv420p")
            fr.pts = i
            fr.time_base = Fraction(1, 24)
            if g is not None:
                g.push(fr)
                fr = g.pull()
            for p in st.encode(fr):
                c.mux(p)
    row = {"clip": name, "frames": int(frames.shape[0]), "files": {}}
    for path, c, st, g in outs:
        for p in st.encode():
            c.mux(p)
        c.close()
        os.replace(path + ".tmp.mp4", path)
        row["files"][os.path.basename(path)] = os.path.getsize(path)
    row["export_s"] = round(time.perf_counter() - t0, 1)
    row["load1"] = round(os.getloadavg()[0], 1)
    print("T1936 EXPORT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    for a in sys.argv[2:]:
        name, src = a.split("=", 1)
        if all(os.path.exists(os.path.join(outdir, f"{name}-{v}.mp4")) for v in VARIANTS):
            continue
        export(name, src, outdir)
    print("T1936 EXPORT DONE", flush=True)

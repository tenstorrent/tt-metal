# Task 1923 export (CPU only, on the box where the raw frames lie: 376 MB a clip is over the copy limit).
# One chain for every clip: the serving worker's export filter hqdn3d=0.0001:0.0001:6:4.5 (rebuilt in numpy, since
# the box has no ffmpeg program and its PyAV has no hqdn3d; checked bit for bit against ffmpeg on the project host by
# check_hqdn3d.py), then unsharp=5:5:A:5:5:0 for each A asked (libavfilter through PyAV; A = 0 means no unsharp),
# then libx264 veryfast crf 17 with the serving worker's x264-params. Frame 0 is sharpened like the rest (the
# serving worker undoes it there; no measure of this task reads frame 0). No sound.
#   export1923.py <out dir> <frames-ARM-sSEED.npy>...     env T1923_SHARP=0,0.25,0.10
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

W, H = 1344, 768
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"


def coefs(dist25):
    """vf_hqdn3d.c precalc_coefs, 8 bit (LUT_BITS 4)."""
    gamma = np.log(0.25) / np.log(1.0 - min(dist25, 252.0) / 255.0 - 0.00001)
    i = np.arange(-4096, 4096, dtype=np.int64)
    f = ((i << 5) + 15) / 512.0
    c = np.rint(np.power(np.maximum(0.0, 1.0 - np.abs(f) / 255.0), gamma) * 256.0 * f).astype(np.int32)
    c[0] = 1 if dist25 else 0
    return c


class Temporal:
    """vf_hqdn3d.c on one plane with a spatial strength whose table is all zero (0.0001): the temporal low-pass."""

    def __init__(self, dist25, spatial=0.0001):
        s = coefs(spatial)
        assert not s[1:].any(), "spatial table is not zero: this rebuild does not hold"
        self.c = coefs(dist25)
        self.prev = None

    def __call__(self, src):
        cur = (src.astype(np.int32) << 8) + 127
        if self.prev is None:
            self.prev = cur.copy()
        new = cur + self.c[((self.prev - cur) >> 4) + 4096]
        self.prev = new & 0xFFFF
        return ((new >> 8) & 0xFF).astype(np.uint8)


class Hqdn3d:
    """hqdn3d=0.0001:0.0001:6:4.5 on planar yuv420p frames of shape (H * 3 / 2, W)."""

    def __init__(self, luma_tmp=6.0, chroma_tmp=4.5):
        self.f = [Temporal(luma_tmp), Temporal(chroma_tmp), Temporal(chroma_tmp)]

    def __call__(self, frame):
        h = frame.shape[0] * 2 // 3
        q = h // 4
        out = np.empty_like(frame)
        out[:h] = self.f[0](frame[:h])
        out[h : h + q] = self.f[1](frame[h : h + q])  # U: two rows of the half-size plane in one row here
        out[h + q :] = self.f[2](frame[h + q :])
        return out


def export(src, outdir, amounts):
    import av

    name = os.path.basename(src)[len("frames-") : -len(".npy")]
    frames = np.load(src, mmap_mode="r")
    assert frames.shape[1:] == (H * 3 // 2, W) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
    t0 = time.perf_counter()
    outs = []
    for a in amounts:
        path = os.path.join(outdir, f"{name}-u{int(round(a * 100)):02d}.mp4")
        c = av.open(path + ".tmp.mp4", "w")
        st = c.add_stream("libx264", rate=24, options={"preset": "veryfast", "crf": "17", "x264-params": X264})
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.codec_context.thread_count = 4
        g = None
        if a:
            g = av.filter.Graph()
            b = g.add_buffer(width=W, height=H, format="yuv420p", time_base=Fraction(1, 24))
            u = g.add("unsharp", f"5:5:{a}:5:5:0")
            k = g.add("buffersink")
            b.link_to(u)
            u.link_to(k)
            g.configure()
        outs.append((path, c, st, g))
    dn = Hqdn3d()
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
    row["av"] = av.__version__
    print("T1923 EXPORT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    amounts = [float(v) for v in os.environ.get("T1923_SHARP", "0,0.25").split(",")]
    for src in sys.argv[2:]:
        name = os.path.basename(src)[len("frames-") : -len(".npy")]
        if all(os.path.exists(os.path.join(outdir, f"{name}-u{int(round(a * 100)):02d}.mp4")) for a in amounts):
            continue
        export(src, outdir, amounts)
    print("T1923 EXPORT DONE", flush=True)

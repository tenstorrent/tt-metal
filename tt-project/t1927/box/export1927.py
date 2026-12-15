# Task 1927 export (CPU only, on the box where the raw frames lie): task 1923's chain (export1923.py: numpy hqdn3d
# checked bit for bit against ffmpeg, libx264 veryfast crf 17 with the serving worker's x264-params) with the export
# variants of this task, each from the same first-generation frames:
#   u00  none (hqdn3d only: the off state)
#   u25  unsharp=5:5:0.25:5:5:0 (as served)
#   k25  the rounding kernel task 1923 named: identity + 0.25 x (identity - unsharp's own 5x5 blur), one integer kernel
#   k15  the same form at 0.15      k10  at 0.10
# Kernel of amount num/den: unsharp's blur is B/256 with B = (1 4 6 4 1) x (1 4 6 4 1); out = p + num/den x (p - blur)
# = (256 (den + num) p - num B.p) / (256 den): off-centre weights -num B, centre 256 (den + num) - 36 num,
# rdiv 1 / (256 den). ffmpeg's convolution rounds to nearest ((int)(sum * rdiv + 0.5)); unsharp floors.
# The check (frame 100 of the first clip, after hqdn3d): each kernel's output against the exactly rounded formula,
# unsharp 0.25 against k25 (shares of -1 / 0 / +1), the fitted strength of each variant, chroma untouched.
#   export1927.py <out dir> <frames-ARM-sSEED.npy>...
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export1923 import H, W, X264, Hqdn3d

B = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]).astype(np.int64)
PATCH = (1024, 120, 128, 128)  # task 1923's wall patch, x y w h
NAMED = (
    "convolution=0m='-1 -4 -6 -4 -1 -4 -16 -24 -16 -4 -6 -24 1244 -24 -6 -4 -16 -24 -16 -4 -1 -4 -6 -4 -1'"
    ":0rdiv=0.0009765625"
)


def kernel(num, den):
    m = -num * B
    m[2, 2] += 256 * (den + num)
    div = 256 * den
    assert m.sum() == div
    return m, div


def conv_args(num, den):
    m, div = kernel(num, den)
    return "0m='" + " ".join(str(int(v)) for v in m.ravel()) + "':0rdiv=" + repr(1.0 / div)


KERN = {"k25": (1, 4), "k15": (3, 20), "k10": (1, 10)}
VARIANTS = {"u00": None, "u25": ("unsharp", "5:5:0.25:5:5:0"), **{k: ("convolution", conv_args(*v)) for k, v in KERN.items()}}
assert "convolution=" + VARIANTS["k25"][1] == NAMED, VARIANTS["k25"][1]


def graph(spec):
    import av

    g = av.filter.Graph()
    b = g.add_buffer(width=W, height=H, format="yuv420p", time_base=Fraction(1, 24))
    f = g.add(spec[0], spec[1])
    k = g.add("buffersink")
    b.link_to(f)
    f.link_to(k)
    g.configure()
    return g


def check(y):
    """One frame (planar yuv420p after hqdn3d) through every variant's filter; the rows of the kernel check."""
    import av

    p = y[:H].astype(np.int64)
    win = np.lib.stride_tricks.sliding_window_view(p, (5, 5))  # interior pixels only: no border rule in the check
    bsum = np.einsum("ijkl,kl->ij", win, B)
    pc = p[2:-2, 2:-2]
    x0, y0, w, h = PATCH
    wall = (slice(y0 - 2, y0 - 2 + h), slice(x0 - 2, x0 - 2 + w))
    outs, rows = {}, {}
    for name, spec in VARIANTS.items():
        if spec is None:
            continue
        g = graph(spec)
        fr = av.VideoFrame.from_ndarray(y, format="yuv420p")
        fr.pts, fr.time_base = 0, Fraction(1, 24)
        g.push(fr)
        o = g.pull().to_ndarray(format="yuv420p")
        assert o.shape == y.shape, o.shape
        q = o[:H].astype(np.int64)[2:-2, 2:-2]
        outs[name] = q
        e = pc - bsum / 256.0
        row = {
            "filter": spec[0] + "=" + spec[1],
            "chroma_changed": int((o[H:] != y[H:]).sum()),
            "strength_fit": round(float(((q - pc) * e).sum() / (e * e).sum()), 4),
            "mean_shift": round(float((q - pc).mean()), 4),
            "mean_shift_wall": round(float((q - pc)[wall].mean()), 4),
        }
        if name in KERN:
            m, div = kernel(*KERN[name])
            s = (256 * (KERN[name][1] + KERN[name][0])) * pc - KERN[name][0] * bsum
            want = np.clip((2 * s + div) // (2 * div), 0, 255)
            row["differs_from_exact_rounding"] = int((q != want).sum())
            row["of"] = int(q.size)
            row["weights"] = [int(v) for v in m.ravel()]
            row["rdiv"] = repr(1.0 / div)
        rows[name] = row
    d = outs["u25"] - outs["k25"]
    for label, sl in (("frame", (slice(None), slice(None))), ("wall", wall)):
        v = d[sl]
        rows["u25"][f"minus_k25_{label}"] = {
            "-1": round(float((v == -1).mean()), 4),
            "0": round(float((v == 0).mean()), 4),
            "+1": round(float((v == 1).mean()), 4),
            "other": round(float((np.abs(v) > 1).mean()), 6),
        }
    return rows


def export(src, outdir, do_check):
    import av

    name = os.path.basename(src)[len("frames-") : -len(".npy")]
    frames = np.load(src, mmap_mode="r")
    assert frames.shape[1:] == (H * 3 // 2, W) and frames.dtype == np.uint8, (frames.shape, frames.dtype)
    t0 = time.perf_counter()
    outs = []
    for v, spec in VARIANTS.items():
        path = os.path.join(outdir, f"{name}-{v}.mp4")
        c = av.open(path + ".tmp.mp4", "w")
        st = c.add_stream("libx264", rate=24, options={"preset": "veryfast", "crf": "17", "x264-params": X264})
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.codec_context.thread_count = 4
        outs.append((path, c, st, graph(spec) if spec else None))
    dn = Hqdn3d()
    for i in range(frames.shape[0]):
        y = dn(np.ascontiguousarray(frames[i]))
        if do_check and i == 100:
            print("T1927 KCHECK " + json.dumps({"clip": name, "frame": i, "rows": check(y)}), flush=True)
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
    print("T1927 EXPORT " + json.dumps(row), flush=True)


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    first = True
    for src in sys.argv[2:]:
        name = os.path.basename(src)[len("frames-") : -len(".npy")]
        if not first and all(os.path.exists(os.path.join(outdir, f"{name}-{v}.mp4")) for v in VARIANTS):
            continue
        export(src, outdir, first)
        first = False
    print("T1927 EXPORT DONE", flush=True)

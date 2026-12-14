#!/usr/bin/env python3
"""read1815.py (task 1815): the model-free reads of a twin and an arm clip, on a box with no ffmpeg binary.
Frames come through PyAV (the lane's venv: av, numpy, PIL). The measures are the ones of the earlier Flash reads:
  flt    text flicker of tt-project/t1700/flicker1634c.py: frames to 672x384 rgb24 (bicubic), luma 0.299R+0.587G+0.114B,
         |frame n+1 - frame n| without the last 8 changes, on the clip's own stillest 10 % of pixels (and on the twin's)
  fine   first + last flicker of t1781/fine1781a.py (first.py's windows): mean |f[t+1]-f[t]| over frames 24..last with
         each frame's mean step removed, in sign text (1150,300,192) and leaves (0,270,192); grey as ffmpeg -pix_fmt gray
  luma   mean luma of frames 0-12 (and 24, 120) on the grey scale and as the Y plane stores it; the start picture's
         mean (cover-cropped, full-range BT.601 luma: first.py's scale)
  detail hair scale (mean |3x3 Laplacian|) and edge scale (mean gradient magnitude at half size) of
         t1736/detail1736.py at frames 0, 8, 24, the same of the start picture, and first.py's sharpness share
  corr   the correction try: frame 0 fitted on the start picture (Y0 = a * picture + b, 5x5 box blur, as dark.py and
         t1781/luma1781b.py fit it), inverted on each frame; mean luma of frames 0-12 after it
  pair   first 2 s (48 frames) of twin and arm, a centre crop of 480x360 shown at 2x (pixels doubled), twin left and
         arm right, one encode (x264 preset fast crf 18, 24 frames a second); the page adds |frame n - frame n-1| x 8
         under each half
usage:
  read1815.py check OUT.json fine=CLIP flt=CLIP          (the reader against recorded figures)
  read1815.py reads OUT.json EXPORT_DIR ENC23_DIR LABEL START_PICTURE   (every row of the 12 timed clips)
  read1815.py pairs OUT_DIR EXPORT_DIR LABEL
Run with python -I at nice 19."""
import json
import math
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEEDS = (42, 43, 44)
KINDS = (("text", "st1s-n243-f4-t-s%d-d3"), ("first+last", "ex4s-n243-f4-e-s%d-d3"))
W23, H23 = 672, 384


def frames(path, fmt, n=None):
    """y: the Y plane as stored; gray: swscale's grey (ffmpeg -pix_fmt gray); rgbs: 672x384 rgb24 bicubic; rgb"""
    out = []
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for f in c.decode(vs):
            if fmt == "y":
                if f.format.name != "yuv420p":
                    f = f.reformat(format="yuv420p")
                a = f.to_ndarray()[: f.height]
            elif fmt == "gray":
                a = f.reformat(format="gray").to_ndarray()
            elif fmt == "rgbs":
                x = f.reformat(width=W23, height=H23, format="rgb24", interpolation="BICUBIC").to_ndarray()
                x = x.astype(np.float32)
                a = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
            else:
                a = f.reformat(format="rgb24").to_ndarray()
            out.append(a)
            if n and len(out) >= n:
                break
    return np.stack(out)


def body_change(path):
    return np.abs(np.diff(frames(path, "rgbs"), axis=0))[:-8]


def flt(base, arm):
    rows, base_still = {}, None
    for side, path in (("base", base), ("arm", arm)):
        change = body_change(path)
        mean_change = change.mean(0)
        own_still = mean_change <= np.percentile(mean_change, 10)
        if base_still is None:
            base_still = own_still
        rows[side] = {
            "on_own_mask": float(change[:, own_still].mean()),
            "on_base_mask": float(change[:, base_still].mean()),
            "frames": int(change.shape[0]) + 9,
        }
        del change
    return rows


def fine(y):
    """y: grey frames, float32"""
    h, w = y.shape[1:]
    v = []
    sx, sy = w / 1344.0, h / 768.0
    for x0, y0, S in ((1150, 300, 192), (0, 270, 192)):
        p, q, n = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[24:, q : q + n, p : p + n]
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        v.append(round(float(np.abs(d).mean()), 4))
    return v


def hair(y):
    lap = 4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:]
    return float(np.abs(lap).mean())


def edge(y):
    h, w = y.shape
    s = y[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    gx = s[1:-1, 2:] - s[1:-1, :-2]
    gy = s[2:, 1:-1] - s[:-2, 1:-1]
    return float(np.hypot(gx, gy).mean() / 2)


def lapvar(f, m=16):
    f = f[m:-m, m:-m]
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a):
    k = 5
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def luma601(path, w, h):
    rgb = np.asarray(cover(Image.open(path).convert("RGB"), w, h), dtype=np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def means(a, idx):
    return [round(float(a[i].mean()), 3) for i in idx if i < len(a)]


IDX = list(range(13)) + [24, 120]


def clip_rows(path, pic):
    g = frames(path, "gray").astype(np.float32)
    y = frames(path, "y", 13)
    r = {
        "frames": int(len(g)),
        "idx": IDX,
        "gray": means(g, IDX),
        "ystored": means(y.astype(np.float32), range(13)),
        "hair": [round(hair(g[i]), 4) for i in (0, 8, 24)],
        "edge": [round(edge(g[i]), 4) for i in (0, 8, 24)],
        "lapvar": [round(lapvar(g[i]), 3) for i in (0, 8, 24)],
        "fine": fine(g),
    }
    if pic is not None:
        a, b = (float(v) for v in np.polyfit(blur(pic).ravel(), blur(g[0]).ravel(), 1))
        r["fit0"] = [round(a, 5), round(b, 4)]
        r["gray_corr"] = [round(float(np.clip((g[i] - b) / a, 0, 255).mean()), 3) for i in range(13)]
    return r, g[0].copy()


def reads(out_path, exp, enc, label, pic_path):
    out = {}
    if os.path.exists(out_path):
        out = json.load(open(out_path))
    pic = None
    for kind, pat in KINDS:
        for s in SEEDS:
            tw, ar = pat % s, pat % s + "-r"
            key = "%s s%d" % (kind, s)
            if key in out:
                continue
            p = lambda t: os.path.join(exp, "%s-%s.mp4" % (label, t))
            e = lambda t: os.path.join(enc, "%s-%s-crf23.mp4" % (label, t))
            row = {"twin": tw, "arm": ar}
            if kind != "text":
                with av.open(p(tw)) as c:
                    w, h = c.streams.video[0].width, c.streams.video[0].height
                pic = luma601(pic_path, w, h)
                row["picture"] = {
                    "mean": round(float(pic.mean()), 3),
                    "hair": round(hair(pic), 4),
                    "edge": round(edge(pic), 4),
                    "lapvar": round(lapvar(pic), 3),
                }
            row["twin_export"], g0t = clip_rows(p(tw), pic if kind != "text" else None)
            row["arm_export"], g0a = clip_rows(p(ar), pic if kind != "text" else None)
            # the oracle for a clip with no start picture: the arm's frame 0 fitted on the twin's frame 0
            a, b = (float(v) for v in np.polyfit(blur(g0t).ravel(), blur(g0a).ravel(), 1))
            g = frames(p(ar), "gray", 13).astype(np.float32)
            row["arm_export"]["fit_twin0"] = [round(a, 5), round(b, 4)]
            row["arm_export"]["gray_corr_twin0"] = [round(float(np.clip((x - b) / a, 0, 255).mean()), 3) for x in g]
            row["flt_crf23"] = flt(e(tw), e(ar))
            row["flt_export"] = flt(p(tw), p(ar))
            row["fine_crf23"] = {
                "twin": fine(frames(e(tw), "gray").astype(np.float32)),
                "arm": fine(frames(e(ar), "gray").astype(np.float32)),
            }
            out[key] = row
            print(key, json.dumps(row)[:400], flush=True)
            with open(out_path + ".tmp", "w") as f:
                json.dump(out, f, indent=1)
            os.replace(out_path + ".tmp", out_path)
    print("READS1815 DONE", len(out), flush=True)


def font(size):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def band(text, w, hgt=32):
    im = Image.new("RGB", (w, hgt), (0, 0, 0))
    ImageDraw.Draw(im).text((6, 4), text, font=font(18), fill=(255, 255, 255))
    return np.asarray(im)


X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
CW, CH, N2S = 480, 360, 48


def crop2(a):
    """centre crop CWxCH of every frame, pixels doubled"""
    h, w = a.shape[1:3]
    x, y = (w - CW) // 2, (h - CH) // 2
    c = a[:, y : y + CH, x : x + CW]
    return c.repeat(2, axis=1).repeat(2, axis=2)


def write(path, fr):
    with av.open(path + ".tmp.mp4", "w") as oc:
        st = oc.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt = fr.shape[2], fr.shape[1], "yuv420p"
        st.options = {"preset": "fast", "crf": "18", "x264-params": X264}
        for a in fr:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")):
                oc.mux(pk)
        for pk in st.encode():
            oc.mux(pk)
    os.replace(path + ".tmp.mp4", path)
    print("PAIR", path, fr.shape, os.path.getsize(path), flush=True)


def pairs(out_dir, exp, label):
    os.makedirs(out_dir, exist_ok=True)
    for kind, pat in KINDS:
        tw, ar = pat % 42, pat % 42 + "-r"
        t = crop2(frames(os.path.join(exp, "%s-%s.mp4" % (label, tw)), "rgb", N2S))
        a = crop2(frames(os.path.join(exp, "%s-%s.mp4" % (label, ar)), "rgb", N2S))
        w = t.shape[2]
        lt = band("twin: Flash 4-step dense, full size (%s, seed 42, first 2 s, centre crop at 2x)" % kind, w)
        la = band("arm: forward 1 at two-thirds size, forwards 2-4 full size (our own lever, off)", w)
        top = np.concatenate([np.concatenate([lt, la], 1)[None].repeat(len(t), 0), np.concatenate([t, a], 2)], 1)
        name = "pair-%s-s42" % ("text" if kind == "text" else "firstlast")
        write(os.path.join(out_dir, name + ".mp4"), top)

        def dif(x):
            d = np.abs(np.diff(x.astype(np.int16), axis=0, prepend=x[:1].astype(np.int16))) * 8
            return np.clip(d, 0, 255).astype(np.uint8)

        ld = band("|frame n - frame n-1| x 8, twin", w)
        le = band("|frame n - frame n-1| x 8, arm", w)
        low = np.concatenate(
            [np.concatenate([ld, le], 1)[None].repeat(len(t), 0), np.concatenate([dif(t), dif(a)], 2)], 1
        )
        write(os.path.join(out_dir, name + "-diff.mp4"), np.concatenate([top, low], 1))
    print("PAIRS1815 DONE", flush=True)


def check(out_path, args):
    out = {}
    for a in args:
        k, c = a.split("=", 1)
        if k == "fine":
            out["fine_gray"] = fine(frames(c, "gray").astype(np.float32))
            out["fine_ystored"] = fine(frames(c, "y").astype(np.float32))
        else:
            ch = body_change(c)
            mc = ch.mean(0)
            out["flt_own"] = float(ch[:, mc <= np.percentile(mc, 10)].mean())
    print("CHECK1815", json.dumps(out), flush=True)
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "check":
        check(sys.argv[2], sys.argv[3:])
    elif m == "reads":
        reads(*sys.argv[2:7])
    elif m == "pairs":
        pairs(*sys.argv[2:5])
    else:
        sys.exit(2)

#!/usr/bin/env python3
"""fit1136.py: the two fits of RULE.txt (/home/smarton/fasth3/private/darkening/RULE.txt).
M1 = dark.py's fit (5x5 mean, all pixels), M2 = the same on 32x32 px block means.
  fit1136.py clip PICTURE CLIP [FRAME...]      stored luma of the clip's frames against the picture (cover-cropped)
  fit1136.py yuv  PICTURE FILE.yuv W H [FRAME...]   the same on raw yuv420p frames
  fit1136.py pair CLIP A B                     frame B against frame A of one clip (all pixels, both measures)
  fit1136.py png  PICTURE DIR [FRAME...]       lossless RGB frames DIR/%04d.png (a CPU reference's): each against the
                                               picture as 16 + 219/255 * luma, and each but the first against the first
As a module: fits(pic_luma_fullrange, stored_luma) -> dict, row(label, d) -> str.
"""
import json, math, subprocess, sys

import numpy as np
from PIL import Image

FAITHFUL = (219.0 / 255.0, 16.0)


def cover(img, w, h):  # dark.py's crop
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a, k=5):  # dark.py's 5x5 mean
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def blocks(a, k=32):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].astype(np.float64).reshape(h // k, k, w // k, k).mean((1, 3))


def luma601(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def fits(pic, y, line=FAITHFUL):
    """pic: full-range luma of the source (H, W); y: stored luma (H, W). Both measures, and the line's distance from
    `line` at source luma 30 and 220."""
    out = {}
    for name, f in (("m1", blur), ("m2", blocks)):
        a, b = np.polyfit(f(pic).ravel(), f(y).ravel(), 1)
        out[name] = {"a": round(float(a), 4), "b": round(float(b), 2),
                     "d30": round(float(a * 30 + b - (line[0] * 30 + line[1])), 2),
                     "d220": round(float(a * 220 + b - (line[0] * 220 + line[1])), 2)}
    ref = line[0] * pic + line[1]
    out["mean_d"] = round(float(y.mean() - ref.mean()), 2)
    out["psnr"] = round(float(10 * np.log10(255.0**2 / max(1e-9, float(((y - ref) ** 2).mean())))), 2)
    return out


def row(label, d):
    return "%-34s M2 %.3f x %+5.1f (%+.1f at 30, %+.1f at 220) | M1 %.3f x %+5.1f (%+.1f, %+.1f) | mean %+.1f | PSNR %.1f" % (
        label, d["m2"]["a"], d["m2"]["b"], d["m2"]["d30"], d["m2"]["d220"],
        d["m1"]["a"], d["m1"]["b"], d["m1"]["d30"], d["m1"]["d220"], d["mean_d"], d["psnr"])


def probe(clip):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "json", clip], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["width"]), int(s["height"])


def clip_luma(clip, idx):
    """Stored Y planes of the frames `idx` (as the file stores them, no range conversion)."""
    w, h = probe(clip)
    sel = "+".join("eq(n\\,%d)" % i for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "select='%s'" % sel, "-vsync", "0", "-f",
                          "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    fs = w * h * 3 // 2
    return {i: np.frombuffer(raw[k * fs:k * fs + w * h], np.uint8).reshape(h, w).astype(np.float32)
            for k, i in enumerate(sorted(idx)) if len(raw) >= (k + 1) * fs}


def yuv_luma(path, w, h, idx):
    fs = w * h * 3 // 2
    m = np.memmap(path, np.uint8, "r")
    return {i: np.array(m[i * fs:i * fs + w * h]).reshape(h, w).astype(np.float32) for i in idx if (i + 1) * fs <= m.size}


def pic_luma(picture, w, h):
    return luma601(cover(Image.open(picture).convert("RGB"), w, h))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "clip":
        pic, clip = sys.argv[2:4]
        idx = [int(x) for x in sys.argv[4:]] or [0]
        w, h = probe(clip)
        p = pic_luma(pic, w, h)
        for i, y in clip_luma(clip, idx).items():
            print(row("%s f%d" % (clip.split("/")[-1][:26], i), fits(p, y)))
    elif mode == "yuv":
        pic, path, w, h = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        idx = [int(x) for x in sys.argv[6:]] or [0]
        p = pic_luma(pic, w, h)
        for i, y in yuv_luma(path, w, h, idx).items():
            print(row("%s f%d" % (path.split("/")[-1][:26], i), fits(p, y)))
    elif mode == "pair":
        clip, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        ys = clip_luma(clip, [a, b])
        print(row("%s f%d vs f%d" % (clip.split("/")[-1][:20], b, a), fits(ys[a], ys[b], line=(1.0, 0.0))))
    elif mode == "png":
        pic, d = sys.argv[2:4]
        idx = [int(x) for x in sys.argv[4:]] or [0]
        stored = lambda i: 16.0 + 219.0 / 255.0 * luma601(np.asarray(Image.open("%s/%04d.png" % (d, i)).convert("RGB")))
        ys = {i: stored(i) for i in idx}
        h, w = ys[idx[0]].shape
        p = pic_luma(pic, w, h)
        for i in idx:
            print(row("f%d against the picture" % i, fits(p, ys[i])))
        for i in idx[1:]:
            print(row("f%d against f%d" % (i, idx[0]), fits(ys[idx[0]], ys[i], line=(1.0, 0.0))))

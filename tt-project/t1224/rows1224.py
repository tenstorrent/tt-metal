#!/usr/bin/env python3
"""rows1224.py: the rows of task #1224's RULE.txt (/home/smarton/fasth3/private/first-frame-drop/RULE.txt).
  rows1224.py export CLIPS.json OUTDIR     the served recipe (x264 veryfast crf 17, yuv420p, no filter, no frame-0 pin)
                                           of every lossless source in CLIPS.json, as OUTDIR/<name>.served.mp4
  rows1224.py rows CLIPS.json OUTDIR       one row a (clip, export): frame 0 against the start picture
CLIPS.json: [{"name", "what", "picture", "fit": "none|stretch|cover", "w", "h", "yuv" | "png" | "mp4": path}, ...]
  yuv  raw yuv420p frames (a device clip's lossless frames); png  a folder of %04d.png RGB frames (the authors'
  lossless frames; stored Y = 16 + 219/255 x luma, exact, not rounded); mp4  a clip that exists only encoded.
Measures (all in RULE.txt): D = mean((Y0 - (0.859 pic + 16)) / 0.859), full-range grey levels; D_sh / D_hi where pic is
under 64 / over 192; D_still on the pixels dark.py calls still (5x5 means, |f24 - f8| < 3 and |fL - f24| < 6, L = 120
or the clip's last frame); M2 = fit on 32x32 block means, M1 = on 5x5 means (stored levels; distance from the
faithful line at pic 30 and 220); PSNR of Y0 against the faithful copy.
Run with -I from another directory. Nothing is written beside the inputs."""
import json, math, os, subprocess, sys

import numpy as np
from PIL import Image

G = 219.0 / 255.0
RECIPE = ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24", "-threads", "4"]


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
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def picture(c):
    img = Image.open(c["picture"]).convert("RGB")
    w, h = c["w"], c["h"]
    if img.size != (w, h):
        assert c["fit"] in ("stretch", "cover"), "%s: picture %s is not %dx%d" % (c["name"], img.size, w, h)
        img = img.resize((w, h), Image.LANCZOS) if c["fit"] == "stretch" else cover(img, w, h)
    return np.asarray(img)


def exact_yuv420(rgb):
    """uint8 RGB -> yuv420p planes, BT.601 limited range, float, round to nearest, chroma the 2x2 mean."""
    r, g, b = (rgb[..., i].astype(np.float64) / 255.0 for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb, cr = (b - y) / 1.772, (r - y) / 1.402
    sub = lambda p: np.clip(np.rint(128 + 224 * p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2).mean((1, 3))), 0, 255).astype(np.uint8)
    return np.clip(np.rint(16 + 219 * y), 0, 255).astype(np.uint8).tobytes() + sub(cb).tobytes() + sub(cr).tobytes()


def count(c):
    if "yuv" in c:
        return os.path.getsize(c["yuv"]) // (c["w"] * c["h"] * 3 // 2)
    if "png" in c:
        return len([f for f in os.listdir(c["png"]) if f.endswith(".png")])
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", c["mp4"]], capture_output=True, text=True, check=True)
    return int(r.stdout.strip().strip(","))


def stored(c, src, idx):
    """Stored Y of frames idx from one source of the clip: 'yuv', 'png' or a path of an encoded file."""
    w, h = c["w"], c["h"]
    fs = w * h * 3 // 2
    if src == "yuv":
        m = np.memmap(c["yuv"], np.uint8, "r")
        return {i: np.array(m[i * fs:i * fs + w * h]).reshape(h, w).astype(np.float64) for i in idx}
    if src == "png":
        return {i: 16.0 + G * luma601(np.asarray(Image.open("%s/%04d.png" % (c["png"], i)).convert("RGB"))) for i in idx}
    sel = "+".join("eq(n\\,%d)" % i for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", "select='%s'" % sel, "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    assert len(raw) == fs * len(idx), "%s: %d bytes for %d frames" % (src, len(raw), len(idx))
    return {i: np.frombuffer(raw[k * fs:k * fs + w * h], np.uint8).reshape(h, w).astype(np.float64) for k, i in enumerate(sorted(idx))}


def measure(pic, ys, last):
    y0 = ys[0]
    ref = G * pic + 16.0
    d = (y0 - ref) / G
    out = {"D": float(d.mean()), "D_sh": float(d[pic < 64].mean()), "D_hi": float(d[pic > 192].mean()),
           "share_sh": float((pic < 64).mean()), "share_hi": float((pic > 192).mean()),
           "psnr": float(10 * np.log10(255.0**2 / ((y0 - ref) ** 2).mean()))}
    for name, f in (("m1", blur), ("m2", blocks)):
        a, b = np.polyfit(f(pic).ravel(), f(y0).ravel(), 1)
        out[name] = [float(a), float(b), float(a * 30 + b - (G * 30 + 16)), float(a * 220 + b - (G * 220 + 16))]
    b8, b24, bl = blur(ys[8]), blur(ys[24]), blur(ys[last])
    still = (np.abs(b24 - b8) < 3) & (np.abs(bl - b24) < 6)
    out["still"] = float(still.mean())
    out["D_still"] = float(blur(d)[still].mean())
    return out


def line(c, export, n, last, r):
    return ("%-30s | %-26s | %3d fr | D %+5.2f  sh %+5.2f  hi %+5.2f  still %+5.2f (%2.0f%%, f8/f24/f%d) | "
            "M2 %.3f x %+5.1f (%+.1f at 30, %+.1f at 220) | M1 %.3f x %+5.1f | PSNR %.1f" % (
                c["name"], export, n, r["D"], r["D_sh"], r["D_hi"], r["D_still"], r["still"] * 100, last,
                r["m2"][0], r["m2"][1], r["m2"][2], r["m2"][3], r["m1"][0], r["m1"][1], r["psnr"]))


if __name__ == "__main__":
    mode, clips, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
    os.makedirs(out, exist_ok=True)
    if mode == "export":
        for c in clips:
            dst = "%s/%s.served.mp4" % (out, c["name"])
            if "mp4" in c or os.path.exists(dst):
                continue
            w, h = c["w"], c["h"]
            if "yuv" in c:
                data = open(c["yuv"], "rb").read()
            else:
                data = b"".join(exact_yuv420(np.asarray(Image.open("%s/%04d.png" % (c["png"], i)).convert("RGB"))) for i in range(count(c)))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (w, h), "-r", "24",
                            "-i", "-", *RECIPE, dst + ".tmp.mp4"], input=data, check=True)
            os.replace(dst + ".tmp.mp4", dst)
            print("exported", dst, flush=True)
    elif mode == "rows":
        rows = []
        for c in clips:
            pic = luma601(picture(c))
            n = count(c)
            last = 120 if n > 120 else n - 1
            idx = [0, 8, 24, last]
            sources = []
            if "yuv" in c:
                sources.append(("lossless frames (yuv420p)", "yuv"))
            if "png" in c:
                sources.append(("lossless frames (RGB, exact)", "png"))
            served = "%s/%s.served.mp4" % (out, c["name"])
            if os.path.exists(served):
                sources.append(("served recipe", served))
            for label, path in c.get("also", []):
                sources.append((label, path))
            if "mp4" in c:
                sources.append((c.get("mp4_label", "its own export"), c["mp4"]))
            print("# %s: %s" % (c["name"], c["what"]))
            for export, src in sources:
                r = measure(pic, stored(c, src, idx), last)
                r.update(name=c["name"], what=c["what"], export=export, frames=n, last=last, picture=c["picture"], size=[c["w"], c["h"]])
                rows.append(r)
                print(line(c, export, n, last, r), flush=True)
        json.dump(rows, open("%s/rows.json" % out, "w"), indent=1)

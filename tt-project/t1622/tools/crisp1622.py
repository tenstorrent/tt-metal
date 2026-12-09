#!/usr/bin/env python3
"""[t1622 copy of /home/smarton/fasth3/private/sharp-chili/crisp.py: env CANVAS=WxH is the size the windows (env WIN) are given in and the clips are read at; with nothing set it computes what the original does]
crisp.py START_PICTURE OUT.jsonl LABEL=CLIP[,usm=AMOUNT]...   (version 2; run with python -I)

How much of the start picture's thin-line contrast a clip keeps (eye outlines, quills, single fur strands), per
frame, in fixed windows. Blur lowers it; grain does not raise it; an export unsharp does not raise it once its
amount is given (`,usm=0.5` behind the clip, or env UNSHARP for every clip of the call).

Per window (1344x768 units; env WIN="name:x,y,w,h;..." replaces):
  eyes 310,395,140,70 (hedgehog's eye outlines)   quill 250,328,200,72 (top-of-head quills)
  head 100,330,320,240 (perframe.py's fur window)  beyes 890,320,140,80 (bunny's eyes)
and band (a = Gaussian 0.5 minus 0.9 px: lines 2-4 px per cycle; c = 0.9 minus 1.6: 4-6 px; e = 2.0 minus 3.5:
8-14 px, the contrast yardstick): luma -> band-pass -> central-difference gradient -> structure tensor over a 3 px
Gaussian -> sqrt of the window mean of (l1 - l2), the gradient energy that has one direction. Lines and edges have
one direction, grain has none. Every figure is that energy over the start picture's in the same window:
1.00 = the picture's thin-line contrast, lower = softer.

usm: serving's export sharpens (ffmpeg unsharp=5:5:AMOUNT: 0.5 ErosMax, 0.25 Mystic, 0.2 the HyperFlow adapters).
A sharpen cannot be told from a crisper source by any band figure (over these bands it is the inverse of a small
blur), so it is taken out before measuring: each frame's spectrum is divided by 1 + AMOUNT * (1 - B), B = the
filter's own 5x5 blur ([1,4,6,4,1]/16 each way). A clip whose export is not known (Chili, TT Console) is measured
as it is: say so on its row. Compare our arms under one raw export, or with usm given.

Rows per clip and window:
  f0     frame 0: the start picture through this clip's decode and export, the same content in every clip.
  all    mean over frames 1..end;   still = the stillest third of the frames;   f8 f24 f120 = single frames.
  wid    (quill only) median thin-line width in px (lines.py).
OUT.jsonl gets one line per clip with every frame's figures (a label already there is not measured again)."""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as G

sys.path.insert(0, "/home/smarton/fasth3/private/sharp-chili")  # t1622: the original's folder (bands.py, lines.py)
from bands import PAD, cover, oriented  # noqa: E402
from lines import lines  # noqa: E402

VERSION = 2
CW, CH = [int(v) for v in os.environ.get("CANVAS", "1344x768").split("x")]  # t1622


def window(Y, spec):  # t1622: sharp-chili/bands.py's window with the canvas in the place of 1344, 768
    x, y, bw, bh = [int(v) for v in spec.split(",")]
    x0, y0 = max(0, min(x - PAD, CW - bw - 2 * PAD)), max(0, min(y - PAD, CH - bh - 2 * PAD))
    return Y[y0:y0 + bh + 2 * PAD, x0:x0 + bw + 2 * PAD]


WINS = {"eyes": "310,395,140,70", "quill": "250,328,200,72", "head": "100,330,320,240"}
if os.environ.get("WIN"):
    WINS = dict(v.split(":") for v in os.environ["WIN"].split(";"))
BANDS = {"a": (0.5, 0.9), "c": (0.9, 1.6), "e": (2.0, 3.5)}
_H = {}


def deusm(y, amount):
    """y: one 8-bit luma frame as float -> the frame before ffmpeg's unsharp=5:5:amount."""
    key = (y.shape, amount)
    if key not in _H:
        by = np.cos(np.pi * np.fft.fftfreq(y.shape[0])) ** 4
        bx = np.cos(np.pi * np.fft.rfftfreq(y.shape[1])) ** 4
        _H[key] = 1.0 + amount * (1.0 - by[:, None] * bx[None, :])
    return np.fft.irfft2(np.fft.rfft2(y) / _H[key], s=y.shape)


def summary(rec):
    out = []
    for wn, d in rec["win"].items():
        mo = np.array(d["motion"][1:])
        still = np.argsort(mo)[:len(mo) // 3] + 1
        row = f"  {wn:5s}"
        for b in ("a", "c", "e"):
            v = np.array(d[b], dtype=float)
            row += f" | {b}: f0 {v[0]:.3f} all {np.nanmean(v[1:]):.3f} still {np.nanmean(v[still]):.3f}"
            if b == "a":
                row += " " + " ".join(f"f{f} {v[f]:.3f}" for f in (8, 24, 120) if f < len(v))
        if "wid" in d:
            w = np.array(d["wid"], dtype=float)
            row += f" | wid f0 {w[0]:.2f} all {np.nanmean(w[1:]):.2f}"
        out.append(row)
    return out


def main(pic, outp, items):
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), CW, CH), dtype=np.float64)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ref = {wn: {b: oriented(window(yp, spec), *s) for b, s in BANDS.items()} for wn, spec in WINS.items()}
    done = {}
    if os.path.exists(outp):
        for ln in open(outp):
            r = json.loads(ln)
            done[r["label"]] = r
    for it in items:
        label, c = it.split("=", 1)
        usm = float(os.environ.get("UNSHARP", "0"))
        if ",usm=" in c:
            c, u = c.rsplit(",usm=", 1)
            usm = float(u)
        if label not in done:
            s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                           "stream=width,height,color_range", "-of", "json", c], stdin=subprocess.DEVNULL,
                                          capture_output=True, text=True).stdout)["streams"][0]
            w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-f", "rawvideo",
                                  "-pix_fmt", "gray", "-"], stdin=subprocess.DEVNULL, capture_output=True).stdout
            n = len(raw) // (w * h)
            Y = np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)
            rec = {"label": label, "clip": c, "frames": n, "usm": usm, "version": VERSION, "win": {}}
            for wn in WINS:
                rec["win"][wn] = {b: [] for b in BANDS}
                rec["win"][wn]["motion"] = []
                if wn == "quill":
                    rec["win"][wn]["wid"] = []
            prev = {}
            for f in range(n):
                fr = Y[f].astype(np.float64)
                if usm:
                    fr = deusm(fr, usm)
                if (w, h) != (CW, CH):
                    fr = np.asarray(Image.fromarray(fr.astype(np.float32)).resize((CW, CH), Image.LANCZOS), dtype=np.float64)
                fr = fr if full else (fr - 16) * 255 / 219
                for wn, spec in WINS.items():
                    a, d = window(fr, spec), rec["win"][wn]
                    for b, sg in BANDS.items():
                        d[b].append(round(oriented(a, *sg) / ref[wn][b], 4))
                    lo = G(a, 2.0)
                    d["motion"].append(0.0 if wn not in prev else round(float(np.abs(lo - prev[wn]).mean()), 3))
                    prev[wn] = lo
                    if wn == "quill":
                        wd = lines(a)[1]
                        d["wid"].append(None if wd != wd else round(wd, 3))
            with open(outp, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            done[label] = rec
        r = done[label]
        print(f"{label}  [{r['frames']} frames" + (f", unsharp {r['usm']} taken out" if r.get("usm") else "") + "]")
        print("\n".join(summary(r)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

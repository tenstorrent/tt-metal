#!/usr/bin/env python3
"""M2 and M3 of RULE-BG.txt (task 1361): is a sign of frame 0 still in the clip?

A window of the clip's own frame 0 is searched in the frames at 25/50/75/100 % (the same
frame indices as bgkept.py), on luma at 672x384, over zoom 0.7..2.6 (as far as the window
fits) and every shift that keeps the window inside the frame, by normalised correlation.
FOUND when the best correlation is 0.50 or more.

  M2 (default): the small sign at the right edge, x 1150, y 300, 192 px square on 1344x768.
  M3 (--win 236,76,496,168): the text block of the big sign, "Greenfield / Home & Ganden".

  signfind.py [--win X,Y,W,H] [--tpl CLIP] [--strip DIR] CLIP...

--tpl CLIP   take the window from frame 0 of that clip instead of the clip's own
             (the wrong-match level: the ex4 sign searched in clips of other scenes).
--strip DIR  write <folder>__<clip>.<m>.jpg there: the five frames with the window drawn
             where the search put it, and under each a crop of that window.

One JSON line per clip on stdout. numpy + PIL + ffmpeg only (no cv2 on this box).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

FW, FH = 1344, 768
LW, LH = 672, 384  # luma search size
FOUND = 0.50
ZOOMS = [round(0.7 + 0.05 * i, 2) for i in range(39)]  # 0.7 .. 2.6
POINTS = (0.25, 0.5, 0.75, 0.999)


def nframes(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=nb_read_packets", "-of", "csv=p=0", path],
        capture_output=True, text=True).stdout.strip().strip(",")
    return int(out)


def grab(path, idx):
    """The frames at the given indices, RGB at 1344x768."""
    sel = "+".join("eq(n\\,%d)" % i for i in sorted(set(idx)))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", "select='%s',scale=%d:%d" % (sel, FW, FH),
         "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, FH, FW, 3)
    got = dict(zip(sorted(set(idx)), a))
    return [got[i] for i in idx]


def luma(rgb, size=None):
    im = Image.fromarray(rgb).convert("L")
    if size:
        im = im.resize(size, Image.BILINEAR)
    return im


def search(img, tpl_im, win):
    """Best normalised correlation of the template over zoom and shift. img: float32 (LH, LW)."""
    F = np.fft.rfft2(img)
    c1 = np.pad(np.cumsum(np.cumsum(img.astype(np.float64), 0), 1), ((1, 0), (1, 0)))
    c2 = np.pad(np.cumsum(np.cumsum(img.astype(np.float64) ** 2, 0), 1), ((1, 0), (1, 0)))
    best = (-1.0, 1.0, 0, 0)
    for z in ZOOMS:
        w, h = int(round(win[2] / 2 * z)), int(round(win[3] / 2 * z))
        if h > LH or w > LW:
            continue
        t = np.asarray(tpl_im.resize((w, h), Image.BILINEAR), np.float32)
        t0 = t - t.mean()
        tn = float((t0 ** 2).sum())
        if tn < 1e-3:
            continue
        num = np.fft.irfft2(F * np.conj(np.fft.rfft2(t0, img.shape)), img.shape)[: LH - h + 1, : LW - w + 1]
        w1 = c1[h:, w:] - c1[:-h, w:] - c1[h:, :-w] + c1[:-h, :-w]
        w2 = c2[h:, w:] - c2[:-h, w:] - c2[h:, :-w] + c2[:-h, :-w]
        var = w2 - w1 ** 2 / (w * h)
        ncc = np.where(var > 4.0 * w * h, num / np.sqrt(np.maximum(var, 1e-6) * tn), 0.0)
        k = int(np.argmax(ncc))
        y, x = divmod(k, ncc.shape[1])
        if ncc[y, x] > best[0]:
            best = (float(ncc[y, x]), z, x * 2, y * 2)
    return best


def strip(frames, rows, out_dir, label, win):
    pw, ph = 448, 256
    ch = min(384, int(round(pw * win[3] / win[2])))  # crop panel height
    cw = int(round(ch * win[2] / win[3]))
    sheet = Image.new("RGB", (pw * 5, ph + ch + 16), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for i, (rgb, r) in enumerate(zip(frames, rows)):
        im = Image.fromarray(rgb)
        x, y = r["x"], r["y"]
        w, h = int(round(win[2] * r["zoom"])), int(round(win[3] * r["zoom"]))
        col = (255, 255, 0) if r["found"] else (255, 40, 40)
        small = im.resize((pw, ph), Image.BILINEAR)
        ds = ImageDraw.Draw(small)
        k = pw / FW
        ds.rectangle([x * k, y * k, (x + w) * k, (y + h) * k], outline=col, width=2)
        sheet.paste(small, (i * pw, 0))
        crop = im.crop((x, y, min(FW, x + w), min(FH, y + h))).resize((cw, ch), Image.BICUBIC)
        sheet.paste(crop, (i * pw + (pw - cw) // 2, ph))
        d.text((i * pw + 4, ph + ch + 2), "f%d corr %.2f zoom %.2f %s" % (
            r["frame"], r["corr"], r["zoom"], "FOUND" if r["found"] else "not found"), fill=col)
    d.text((4, 4), label, fill=(255, 255, 255))
    sheet.save(os.path.join(out_dir, label + ".jpg"), quality=85)


def main(argv):
    tpl_clip = strip_dir = None
    win = (1150, 300, 192, 192)
    clips = []
    it = iter(argv)
    for a in it:
        if a == "--tpl":
            tpl_clip = next(it)
        elif a == "--strip":
            strip_dir = next(it)
        elif a == "--win":
            win = tuple(int(v) for v in next(it).split(","))
        else:
            clips.append(a)
    name = "m2" if win == (1150, 300, 192, 192) else "m3"
    box = (win[0], win[1], win[0] + win[2], win[1] + win[3])
    ext_tpl = None
    if tpl_clip:
        ext_tpl = luma(grab(tpl_clip, [0])[0]).crop(box)
    for p in clips:
        try:
            n = nframes(p)
            idx = [0] + [min(n - 1, int(n * f)) for f in POINTS]
            frames = grab(p, idx)
            tpl = ext_tpl or luma(frames[0]).crop(box)
            rows = [{"frame": 0, "corr": 1.0, "zoom": 1.0, "x": win[0], "y": win[1], "found": True}]
            for i, rgb in zip(idx[1:], frames[1:]):
                c, z, x, y = search(np.asarray(luma(rgb, (LW, LH)), np.float32), tpl, win)
                rows.append({"frame": i, "corr": round(c, 3), "zoom": z, "x": x, "y": y, "found": c >= FOUND})
            base = os.path.basename(p).rsplit(".", 1)[0]
            out = {"path": p, "m": name, "frames": n, "tpl": tpl_clip or "own",
                   "corr": [r["corr"] for r in rows[1:]], "zoom": [r["zoom"] for r in rows[1:]],
                   "xy": [[r["x"], r["y"]] for r in rows[1:]],
                   "found": [r["found"] for r in rows[1:]], "found_all": all(r["found"] for r in rows[1:])}
            print(json.dumps(out), flush=True)
            if strip_dir:
                parts = os.path.dirname(p).split("/")
                tag = parts[-2] if parts[-1] in ("clips", "v1tm025", "v1t") and len(parts) > 1 else parts[-1]
                strip(frames, rows, strip_dir, tag + "__" + base + "." + name, win)
        except Exception as e:  # one bad clip must not end the list
            print(json.dumps({"path": p, "error": repr(e)[:200]}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

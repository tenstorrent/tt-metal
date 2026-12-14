#!/usr/bin/env python3
"""task 1792: first pass and look of a final device clip against the authors' CPU reference clip (same seed and prompt).
  clipcmp1792.py --ref REF.mp4 --ours OURS.mp4 [--start START.png] --label NAME --out DIR
Decode: the ffmpeg binary, every frame of the first video stream, to rgb24 (2 threads, one clip at a time), as
pass1446.py and h3_clip_measures.py call it. Luma = BT.709 weights on the decoded 8-bit RGB, no range correction.
  first pass  luma PSNR, RGB PSNR and luma PCC a frame (99.0 dB = identical frames); the common prefix is compared.
  look        DIR/sheet-fNNN.png for frames 8, 24, 60, last: reference | ours | |luma difference| x4 in grey; with
              --start also DIR/sheet-f000-start.png with the start picture as the first panel.
  flicker     mean |frame n+1 - frame n| of luma, frames 24 to last, on the 20 % of 16x16 blocks that move least in
              the REFERENCE (block mean of the per-pixel temporal std; the outer block is left out), for each clip.
              "still in both" picks the blocks by the larger of the two clips' motion (no pick in one clip's favour).
  luma        with --start: mean luma of frames 0, 8, 24, 60, last minus the start picture's (cover-cropped to the clip).
Writes DIR/clipcmp.json, prints a short table and one FINAL line. A first pass only: no model, no device, no scoring.
Run with python -I (numpy and Pillow).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/usr/bin/ffprobe"
AT = (8, 24, 60)  # and the last compared frame
BLOCK, STILL_SHARE, FLICK_FROM, GAIN = 16, 0.20, 24, 4
LUMA_NOTE = "luma lines are read on raw clips; the serving host corrects them for users"
DECODER = "ffmpeg rgb24 (%s), luma BT.709 on 8-bit RGB" % FFMPEG


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,pix_fmt,color_range,color_space,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def decode(path, size=None):
    """Every frame as (n, h, w, 3) uint8 and the stream's tags; `size` (w, h) rescales a clip of another size."""
    info = probe(path)
    w, h = size or (info["width"], info["height"])
    vf = ["-vf", f"scale={w}:{h}:flags=bicubic"] if (w, h) != (info["width"], info["height"]) else []
    raw = subprocess.run([FFMPEG, "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", *vf, "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, np.uint8)[: n * w * h * 3].reshape(n, h, w, 3), info


def tags(info):
    """(range, matrix) as ffmpeg's default conversion to RGB reads them: untagged = limited range, BT.601."""
    r, m = info.get("color_range", "unknown"), info.get("color_space", "unknown")
    return ("tv" if r == "unknown" else r, "smpte170m" if m in ("unknown", "bt470bg") else m)


def luma(rgb):
    f = rgb.astype(np.float32)
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2, dtype=np.float64))
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def pcc(a, b):
    a = a.astype(np.float64).ravel() - a.mean(dtype=np.float64)
    b = b.astype(np.float64).ravel() - b.mean(dtype=np.float64)
    d = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum()) / d if d else 1.0


def series(v, at, digits):
    low = int(np.argmin(v))
    return {"mean": float(np.mean(v)), "min": float(v[low]), "min_frame": low,
            "at": {str(i): float(v[i]) for i in at}, "frames": [round(float(x), digits) for x in v]}


def block_mean(a):
    """Means of the BLOCK x BLOCK blocks of a frame; the outer ring of blocks (the 16 px border) is left out."""
    h, w = a.shape[0] // BLOCK * BLOCK, a.shape[1] // BLOCK * BLOCK
    return a[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean((1, 3))[1:-1, 1:-1]


def motion_steps(y):
    """y: (n, h, w) luma. A block's motion (mean of its pixels' temporal std) and its mean |frame step| a step."""
    return block_mean(y.std(0)), np.stack([block_mean(np.abs(y[i + 1] - y[i])) for i in range(len(y) - 1)])


def lowest(motion):
    k = max(1, int(round(STILL_SHARE * motion.size)))
    mask = np.zeros(motion.size, bool)
    mask[np.argsort(motion, axis=None, kind="stable")[:k]] = True
    return mask.reshape(motion.shape)


def flicker_rows(mr, sr, mo, so, mask):
    r, o = float(sr[:, mask].mean()), float(so[:, mask].mean())
    return {"ref": r, "ours": o, "ratio": o / r if r > 0 else None,
            "ref_motion": float(mr[mask].mean()), "ours_motion": float(mo[mask].mean())}


def cover(img, w, h):
    """Scale to cover w x h and crop the centre (h3_clip_measures.cover); a picture of the clip's size is kept as is."""
    k = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * k)), max(h, math.ceil(img.height * k))
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x0, y0, x0 + w, y0 + h))


def sheet(path, panels):
    """panels: (label, (h, w, 3) or (h, w) uint8) side by side under a strip of labels."""
    h, w = panels[0][1].shape[:2]
    im = Image.new("RGB", (w * len(panels), h + 32))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(22)
    except TypeError:  # Pillow before 10.1
        font = ImageFont.load_default()
    for k, (label, a) in enumerate(panels):
        im.paste(Image.fromarray(a).convert("RGB"), (k * w, 32))
        draw.text((k * w + 8, 4), label, fill=(255, 255, 255), font=font)
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description="first pass and look of our clip against the authors' CPU reference clip")
    ap.add_argument("--ref", required=True, help="the authors' CPU reference clip")
    ap.add_argument("--ours", required=True, help="the device port's final clip")
    ap.add_argument("--start", help="start picture: adds the luma lines and the frame 0 sheet")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, help="folder for clipcmp.json and the sheets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ref, ri = decode(a.ref)
    h, w = ref.shape[1:3]
    ours, oi = decode(a.ours, (w, h))
    n = min(len(ref), len(ours))
    if n < 2:
        sys.exit(f"clipcmp: too few frames to compare (ref {len(ref)}, ours {len(ours)})")
    last = n - 1
    at = sorted({i for i in AT if i < last} | {last})
    notes = []
    if len(ref) != len(ours):
        notes.append(f"frame counts differ (ref {len(ref)}, ours {len(ours)}): the first {n} are compared, last = {last}")
    if (oi["width"], oi["height"]) != (w, h):
        notes.append(f"ours is {oi['width']}x{oi['height']}: rescaled to {w}x{h} (bicubic) before comparing")
    if tags(ri) != tags(oi):
        notes.append(f"colour tags differ (ref {'/'.join(tags(ri))}, ours {'/'.join(tags(oi))}): each is converted by its own")

    # first pass
    yr, yo = np.empty((n, h, w), np.float32), np.empty((n, h, w), np.float32)
    p_y, p_rgb, cc = [], [], []
    for i in range(n):
        yr[i], yo[i] = luma(ref[i]), luma(ours[i])
        p_y.append(psnr(yr[i], yo[i]))
        p_rgb.append(psnr(ref[i], ours[i]))
        cc.append(pcc(yr[i], yo[i]))
    res = {"label": a.label, "decoder": DECODER, "compared_frames": n, "at": at, "notes": notes,
           "ref": {"path": a.ref, "frames": len(ref), **ri}, "ours": {"path": a.ours, "frames": len(ours), **oi},
           "psnr_luma": series(p_y, at, 3), "psnr_rgb": series(p_rgb, at, 3), "pcc_luma": series(cc, at, 6)}

    # still-area flicker
    lo = FLICK_FROM if n >= FLICK_FROM + 9 else 0
    mr, sr = motion_steps(yr[lo:])
    mo, so = motion_steps(yo[lo:])
    fl = flicker_rows(mr, sr, mo, so, lowest(mr))
    fb = flicker_rows(mr, sr, mo, so, lowest(np.maximum(mr, mo)))
    res["flicker"] = {"block": BLOCK, "share": STILL_SHARE, "frames": [lo, last], "blocks": int(lowest(mr).sum()),
                      **fl, "still_in_both": fb}

    # look
    sheets = []
    for i in at:
        diff = np.clip(np.abs(yo[i] - yr[i]) * GAIN, 0, 255).astype(np.uint8)
        sheets.append(os.path.join(a.out, f"sheet-f{i:03d}.png"))
        sheet(sheets[-1], [(f"reference f{i}", ref[i]), (f"ours f{i} ({a.label})", ours[i]), (f"|luma difference| x{GAIN}", diff)])

    # raw luma against the start picture
    lf = sorted({0, *at})
    names = "/".join("dlast" if i == last else f"d{i}" for i in lf)
    if a.start:
        pic = np.asarray(cover(Image.open(a.start).convert("RGB"), w, h))
        pm = float(luma(pic).mean())
        res["luma_vs_start"] = {"note": LUMA_NOTE, "start": a.start, "start_mean": pm, "frames": lf,
                                "ours": [float(yo[i].mean()) - pm for i in lf], "ref": [float(yr[i].mean()) - pm for i in lf]}
        diff = np.clip(np.abs(yo[0] - yr[0]) * GAIN, 0, 255).astype(np.uint8)
        sheets.append(os.path.join(a.out, "sheet-f000-start.png"))
        sheet(sheets[-1], [("start picture", pic), ("reference f0", ref[0]), (f"ours f0 ({a.label})", ours[0]),
                           (f"|luma difference| x{GAIN}", diff)])
    res["sheets"] = sheets

    def row(name, s, f):
        low = f"{f % s['min']} (f{s['min_frame']})"
        return f"{name:<14}{f % s['mean']:>9}{low:>16}" + "".join(f"{f % s['at'][str(i)]:>9}" for i in at)

    def ratio(d):
        return "n/a" if d["ratio"] is None else f"{d['ratio']:.3f}"

    lines = [f"clipcmp {a.label}: {n} frames compared, {w}x{h}; {DECODER}",
             f"ref   {len(ref)} frames  {a.ref}", f"ours  {len(ours)} frames  {a.ours}",
             *("note: " + t for t in notes),
             f"{'first pass':<14}{'mean':>9}{'min (frame)':>16}" + "".join(f"{'f%d' % i:>9}" for i in at),
             row("luma PSNR dB", res["psnr_luma"], "%.2f"), row("RGB PSNR dB", res["psnr_rgb"], "%.2f"),
             row("luma PCC", res["pcc_luma"], "%.4f"),
             f"still-area flicker, frames {lo}-{last}, the {STILL_SHARE:.0%} of {BLOCK}x{BLOCK} blocks stillest in the reference:",
             f"  ours {fl['ours']:.3f}  ref {fl['ref']:.3f}  ours/ref {ratio(fl)}   (blocks still in both: ours "
             f"{fb['ours']:.3f}  ref {fb['ref']:.3f}  ours/ref {ratio(fb)})"]
    d_ours = d_ref = "n/a"
    if a.start:
        lv = res["luma_vs_start"]
        d_ours, d_ref = ("/".join(f"{v:+.2f}" for v in lv[k]) for k in ("ours", "ref"))
        lines += [LUMA_NOTE, f"{'luma - start':<14}" + "".join(f"{'f%d' % i:>9}" for i in lf) + f"   (start picture mean {pm:.2f})"]
        lines += [f"{k:<14}" + "".join(f"{v:>+9.2f}" for v in lv[k]) for k in ("ours", "ref")]
    final = (f"FINAL {a.label}: PSNR {res['psnr_luma']['mean']:.2f} dB (min {res['psnr_luma']['min']:.2f}) | "
             f"PCC {res['pcc_luma']['mean']:.4f} (min {res['pcc_luma']['min']:.4f}) | flicker ours/ref {ratio(fl)} | "
             f"luma {names} ours {d_ours} ref {d_ref}")
    res["final"] = final
    out = os.path.join(a.out, "clipcmp.json")
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    lines += [f"look: {len(sheets)} sheets {a.out}/sheet-f*.png; numbers {out}", final]
    print("\n".join(lines))


if __name__ == "__main__":
    main()

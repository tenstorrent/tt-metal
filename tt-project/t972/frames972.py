"""t972: per cell and seed, the first-pass PSNR and PCC of each Sol arm against dense, and the look images (from t893's frames893.py).

Decodes every 6th frame of each clip at full size (ffmpeg, 2 threads). PSNR (mean squared error over all sampled
frames, RGB) and PCC (Pearson correlation of the same pixels) against the dense clip of the same seed are a first
pass: reported, never a verdict. Images for the sheet, the same frames of every arm, one column an arm in the order
dense, sol22, sol10, sol10np (an arm whose clip is not on disk yet has no column; the image is redone when it lands):
  png/<cell>_s<seed>_strip.jpg    4 moments (10, 40, 70 and 95% of the clip) as rows, half size
  png/<cell>_s<seed>_crop.jpg     the 40% and the 95% frame as rows: the 672x384 window where the Sol arms differ most
                                  from dense, at 2x (nearest neighbour)
  png/<cell>_s<seed>_full<i>.jpg  the 40% and the 95% frame at full size
Writes <root>/psnr972.json (root: /home/smarton/fasth3/data/t972); a rerun keeps what it has.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t972/frames972.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells972 as C  # noqa: E402

W, H, EVERY = 1344, 768, 6
CW, CH, STEP = 672, 384, 16  # the crop window and the grid it is searched on
OUT = C.R / "psnr972.json"
PNG = C.SHEET / "png"
MOMENTS = (0.10, 0.40, 0.70, 0.95)
FONT = ImageFont.load_default(size=26)
BIG = ImageFont.load_default(size=44)  # the full-size and the 2x images are 4 frames wide


def frames(mp4):
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", mp4, "-an", "-vf", f"select=not(mod(n\\,{EVERY}))", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, H, W, 3)


def db(mse):
    return float(10 * np.log10(255.0**2 / max(float(mse), 1e-12)))


def compare(x, y, n):
    """PSNR and PCC of the first n sampled frames of two clips, a frame at a time (little memory)."""
    per = np.empty(n)
    sx = sy = sxx = syy = sxy = 0.0
    for i in range(n):
        a, b = x[i].astype(np.float64), y[i].astype(np.float64)
        per[i] = ((a - b) ** 2).mean()
        sx += a.sum(); sy += b.sum(); sxx += (a * a).sum(); syy += (b * b).sum(); sxy += (a * b).sum()
    m = float(n * H * W * 3)
    var = (sxx / m - (sx / m) ** 2) * (syy / m - (sy / m) ** 2)
    pcc = (sxy / m - sx / m * sy / m) / var**0.5 if var > 0 else float("nan")
    return dict(psnr=db(per.mean()), psnr_first=db(per[0]), psnr_last=db(per[-1]), psnr_worst=db(per.max()), pcc=float(pcc))


def window(ref, others):
    """Top-left corner of the CW x CH window where the other arms' frames differ most from the reference frame."""
    if not others:
        return (W - CW) // 2, (H - CH) // 2
    d = sum(np.abs(o.astype(np.int16) - ref).mean(axis=2) for o in others)
    s = np.pad(d.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    ys, xs = np.arange(0, H - CH + 1, STEP), np.arange(0, W - CW + 1, STEP)
    tot = s[ys[:, None] + CH, xs[None, :] + CW] - s[ys[:, None], xs[None, :] + CW] - s[ys[:, None] + CH, xs[None, :]] + s[ys[:, None], xs[None, :]]
    j, i = np.unravel_index(int(tot.argmax()), tot.shape)
    return int(xs[i]), int(ys[j])


def text(sheet, xy, words, font=FONT):
    ImageDraw.Draw(sheet).text(xy, words, font=font, fill=(255, 255, 0), stroke_width=3, stroke_fill=(0, 0, 0))


def look(name, clip, have, picks):
    """The strip, the 2x crops and the full-size frames of one cell and seed; returns the crop windows."""
    cols = len(have)
    strip = Image.new("RGB", (W // 2 * cols, H // 2 * len(picks)))
    for row, i in enumerate(picks):
        for col, arm in enumerate(have):
            strip.paste(Image.fromarray(clip[arm][i]).resize((W // 2, H // 2), Image.LANCZOS), (col * W // 2, row * H // 2))
            text(strip, (col * W // 2 + 8, row * H // 2 + 6), f"{arm}, frame {i * EVERY + 1}")
    crops = []
    crop = Image.new("RGB", (W * cols, H * 2))
    for j, i in enumerate((picks[1], picks[3])):
        x0, y0 = window(clip[have[0]][i], [clip[a][i] for a in have[1:]])
        crops.append(dict(frame=i * EVERY + 1, x0=x0, y0=y0, w=CW, h=CH))
        full = Image.new("RGB", (W * cols, H))
        for col, arm in enumerate(have):
            full.paste(Image.fromarray(clip[arm][i]), (col * W, 0))
            text(full, (col * W + 8, 6), f"{arm}, frame {i * EVERY + 1}", BIG)
            crop.paste(Image.fromarray(clip[arm][i][y0 : y0 + CH, x0 : x0 + CW]).resize((W, H), Image.NEAREST), (col * W, j * H))
            text(crop, (col * W + 8, j * H + 6), f"{arm}, frame {i * EVERY + 1}, x {x0}-{x0 + CW}, y {y0}-{y0 + CH} at 2x", BIG)
        full.save(PNG / f"{name}_full{j}.jpg", quality=92)
    crop.save(PNG / f"{name}_crop.jpg", quality=92)
    strip.save(PNG / f"{name}_strip.jpg", quality=90)  # last: the strip marks the set as made
    return crops


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    got = json.loads(OUT.read_text()) if OUT.exists() else {}
    seeds = C.seeds()
    for c in C.cells():
        for s in seeds:
            name = f"{c['id']}_s{s}"
            have = [a for a in C.ARMS if C.ready(c["stems"][a](s))]
            if C.REF not in have:
                continue
            stamps = {a: C.stamp(c["stems"][a](s)) for a in have}
            if got.get(name, {}).get("stamps") == stamps and (PNG / f"{name}_strip.jpg").exists():
                continue
            clip = {a: frames(c["stems"][a](s) + ".mp4") for a in have}
            n = min(len(v) for v in clip.values())
            picks = [min(n - 1, round(m * (n - 1))) for m in MOMENTS]
            pairs = {a: compare(clip[C.REF], clip[a], n) for a in have if a != C.REF}
            crops = look(name, clip, have, picks)
            got[name] = dict(cell=c["id"], seed=s, arms=have, stamps=stamps, sampled=int(n), frames={a: int(len(v)) for a, v in clip.items()},
                             picks=[int(i * EVERY + 1) for i in picks], crops=crops, pairs=pairs)
            del clip
            C.save(OUT, got)
            for a, p in pairs.items():
                print(f"[frames972] {name} {a} against dense: PSNR {p['psnr']:.2f} dB (first frame {p['psnr_first']:.2f}, last {p['psnr_last']:.2f}, "
                      f"worst {p['psnr_worst']:.2f}), PCC {p['pcc']:.4f}, {n} frames", flush=True)
    for c in C.cells():
        for a in C.ARMS:
            rs = [got[f"{c['id']}_s{s}"]["pairs"][a] for s in seeds if a in got.get(f"{c['id']}_s{s}", {}).get("pairs", {})]
            if rs:
                print(f"{c['id']} {a} against dense: PSNR mean {np.mean([r['psnr'] for r in rs]):.2f} dB (min {min(r['psnr'] for r in rs):.2f}), "
                      f"PCC mean {np.mean([r['pcc'] for r in rs]):.4f} (min {min(r['pcc'] for r in rs):.4f}), n={len(rs)}")


if __name__ == "__main__":
    main()

"""t893: per cell and seed, the first-pass PSNR and PCC of the 4-forward against the 8-forward clip, and the look images.

Decodes every 6th frame of both clips at full size (ffmpeg, 2 threads). PSNR (mean squared error over all sampled
frames, RGB) and PCC (Pearson correlation of the same pixels) are a first pass: two step counts give two different
videos, so a low value is reported and is never a verdict. Images for the sheet, the same frames of both clips:
  png/<cell>_s<seed>_strip.jpg   4 moments (10, 40, 70 and 95% of the clip), 8 forwards on top, 4 forwards below, half size
  png/<cell>_s<seed>_full<i>.jpg the 40% and the 95% frame at full size, 8 forwards left, 4 forwards right
Writes /home/smarton/fasth3/data/t893/psnr893.json; a rerun keeps what it has.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t893/frames893.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells893 as C  # noqa: E402

W, H, EVERY = 1344, 768, 6
OUT = C.R / "psnr893.json"
PNG = C.SHEET / "png"
MOMENTS = (0.10, 0.40, 0.70, 0.95)


def frames(mp4):
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", mp4, "-an", "-vf", f"select=not(mod(n\\,{EVERY}))", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, H, W, 3)


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    got = json.loads(OUT.read_text()) if OUT.exists() else {}
    for c in C.cells():
        for s in C.SEEDS:
            a, b = c["stems"][8](s), c["stems"][4](s)
            key = f"{c['id']}_s{s}"
            strip = PNG / f"{key}_strip.jpg"
            if not (Path(a + ".mp4").exists() and Path(b + ".mp4").exists()):
                continue
            if got.get(key, {}).get("stems") == [a, b] and strip.exists():
                continue
            x, y = frames(a + ".mp4"), frames(b + ".mp4")
            n = min(len(x), len(y))
            xf, yf = x[:n].astype(np.float32), y[:n].astype(np.float32)
            mse = float(((xf - yf) ** 2).mean(dtype=np.float64))
            per = ((xf - yf) ** 2).mean(axis=(1, 2, 3), dtype=np.float64)
            xm, ym = xf.mean(dtype=np.float64), yf.mean(dtype=np.float64)
            cov = float(((xf - xm) * (yf - ym)).mean(dtype=np.float64))
            pcc = cov / float(np.sqrt(((xf - xm) ** 2).mean(dtype=np.float64) * ((yf - ym) ** 2).mean(dtype=np.float64)))
            del xf, yf
            picks = [min(n - 1, round(m * (n - 1))) for m in MOMENTS]
            sheet = Image.new("RGB", (W // 2 * len(picks), H))
            for col, i in enumerate(picks):
                for row, clip in enumerate((x, y)):
                    sheet.paste(Image.fromarray(clip[i]).resize((W // 2, H // 2), Image.LANCZOS), (col * W // 2, row * H // 2))
            sheet.save(strip, quality=90)
            for j, i in enumerate((picks[1], picks[3])):
                pair = Image.new("RGB", (W * 2, H))
                pair.paste(Image.fromarray(x[i]), (0, 0))
                pair.paste(Image.fromarray(y[i]), (W, 0))
                pair.save(PNG / f"{key}_full{j}.jpg", quality=92)
            got[key] = dict(
                stems=[a, b], cell=c["id"], seed=s, sampled=int(n), frames_8=int(len(x)), frames_4=int(len(y)),
                psnr=float(10 * np.log10(255.0**2 / max(mse, 1e-12))), psnr_first=float(10 * np.log10(255.0**2 / max(per[0], 1e-12))),
                psnr_last=float(10 * np.log10(255.0**2 / max(per[-1], 1e-12))), pcc=pcc, picks=[int(i * EVERY) for i in picks],
            )
            tmp = OUT.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(got, indent=1))
            tmp.rename(OUT)
            g = got[key]
            print(f"[frames893] {key}: PSNR {g['psnr']:.2f} dB (first frame {g['psnr_first']:.2f}, last {g['psnr_last']:.2f}), PCC {g['pcc']:.4f}, {n} frames", flush=True)
    for c in C.cells():
        rs = [got[f"{c['id']}_s{s}"] for s in C.SEEDS if f"{c['id']}_s{s}" in got]
        if rs:
            print(f"{c['id']}: PSNR mean {np.mean([r['psnr'] for r in rs]):.2f} dB (min {min(r['psnr'] for r in rs):.2f}), "
                  f"PCC mean {np.mean([r['pcc'] for r in rs]):.4f} (min {min(r['pcc'] for r in rs):.4f}), n={len(rs)}")


if __name__ == "__main__":
    main()

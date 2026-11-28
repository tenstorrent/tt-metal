"""t890: per prompt and seed, the first-pass PSNR and PCC of every arm against dense and against Sol, and the look images.

Decodes every 6th frame of each arm's clip at full size (ffmpeg, 2 threads). PSNR (mean squared error over all sampled
frames, RGB) and PCC (Pearson correlation of the same pixels) are a first pass: two attention settings give two
different videos, so a low value is reported and is never a verdict. Images for the sheet, the same frames of every arm:
  png/<prompt>_s<seed>_strip.jpg         4 moments (10, 40, 70 and 95% of the clip), one row an arm, a third of full size
  png/<prompt>_s<seed>_<arm>_full<i>.jpg the 40% and the 95% frame of each arm at full size
  png/<prompt>_s<seed>_diff<i>.jpg       the same two frames: |arm - Sol| x 4 for held and maskheld (where they differ)
Writes /home/smarton/fasth3/data/t890/psnr890.json; a rerun keeps what it has.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t890/frames890.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import json
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells890 as C  # noqa: E402

W, H, EVERY = 1344, 768, 6
OUT = C.R / "psnr890.json"
PNG = C.SHEET / "png"
MOMENTS = (0.10, 0.40, 0.70, 0.95)


def frames(mp4):
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", mp4, "-an", "-vf", f"select=not(mod(n\\,{EVERY}))", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, H, W, 3)


def compare(x, y):
    n = min(len(x), len(y))
    xf, yf = x[:n].astype(np.float32), y[:n].astype(np.float32)
    per = ((xf - yf) ** 2).mean(axis=(1, 2, 3), dtype=np.float64)
    xm, ym = xf.mean(dtype=np.float64), yf.mean(dtype=np.float64)
    cov = float(((xf - xm) * (yf - ym)).mean(dtype=np.float64))
    pcc = cov / float(np.sqrt(((xf - xm) ** 2).mean(dtype=np.float64) * ((yf - ym) ** 2).mean(dtype=np.float64)))
    psnr = lambda mse: float(10 * np.log10(255.0**2 / max(float(mse), 1e-12)))
    return dict(psnr=psnr(per.mean()), psnr_first=psnr(per[0]), psnr_last=psnr(per[-1]), psnr_min_frame=psnr(per.max()), pcc=pcc, sampled=int(n))


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    got = json.loads(OUT.read_text()) if OUT.exists() else {}
    for prompt, seed in C.CLIPS:
        key = f"{prompt}_s{seed}"
        arms = [a for a in C.ARMS if Path(C.stem(a, prompt, seed) + ".mp4").exists()]
        strip = PNG / f"{key}_strip.jpg"
        if len(arms) < 2 or (got.get(key, {}).get("arms") == arms and strip.exists()):
            continue
        clip = {a: frames(C.stem(a, prompt, seed) + ".mp4") for a in arms}
        n = min(len(v) for v in clip.values())
        pairs = {}
        for ref in ("dense", "sol"):
            for a in arms:
                if ref in clip and a != ref and not (ref == "sol" and a == "dense"):
                    pairs[f"{a}_vs_{ref}"] = compare(clip[a], clip[ref])
        picks = [min(n - 1, round(m * (n - 1))) for m in MOMENTS]
        sheet = Image.new("RGB", (W // 3 * len(picks), H // 3 * len(arms)))
        for row, a in enumerate(arms):
            for col, i in enumerate(picks):
                sheet.paste(Image.fromarray(clip[a][i]).resize((W // 3, H // 3), Image.LANCZOS), (col * (W // 3), row * (H // 3)))
        sheet.save(strip, quality=90)
        for j, i in enumerate((picks[1], picks[3])):
            for a in arms:
                Image.fromarray(clip[a][i]).save(PNG / f"{key}_{a}_full{j}.jpg", quality=92)
            diffs = [a for a in ("held", "maskheld") if a in clip and "sol" in clip]
            if diffs:
                d = Image.new("RGB", (W * len(diffs), H))
                for col, a in enumerate(diffs):
                    delta = np.abs(clip[a][i].astype(np.int16) - clip["sol"][i].astype(np.int16)) * 4
                    d.paste(Image.fromarray(np.clip(delta, 0, 255).astype(np.uint8)), (col * W, 0))
                d.save(PNG / f"{key}_diff{j}.jpg", quality=88)
        got[key] = dict(arms=arms, prompt=prompt, seed=seed, frames={a: int(len(v)) for a, v in clip.items()}, picks=[int(i * EVERY) for i in picks], pairs=pairs)
        C.save(OUT, got)
        print(f"[frames890] {key}: " + "; ".join(f"{k} PSNR {v['psnr']:.2f} dB PCC {v['pcc']:.4f}" for k, v in pairs.items()), flush=True)
        del clip
    for pair in ("sol_vs_dense", "held_vs_dense", "maskheld_vs_dense", "held_vs_sol", "maskheld_vs_sol"):
        rs = [g["pairs"][pair] for g in got.values() if pair in g.get("pairs", {})]
        if rs:
            print(f"{pair}: PSNR mean {np.mean([r['psnr'] for r in rs]):.2f} dB (min {min(r['psnr'] for r in rs):.2f}), "
                  f"PCC mean {np.mean([r['pcc'] for r in rs]):.4f} (min {min(r['pcc'] for r in rs):.4f}), n={len(rs)}")


if __name__ == "__main__":
    main()

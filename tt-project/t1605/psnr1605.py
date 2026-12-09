#!/usr/bin/env python3
"""psnr1605.py: task 1605's first-pass rows, PSNR and PCC of the luma plane of an 8-step arm against the 8-step as
served on the same seed and noise, from the lossless frames on record (CPU only, run through fasth3-cpu).
Waits for measure1605b to end first (one fasth3-cpu process at a time per task). Prints one PSNR line per pair."""
import json
import sys
import time
from pathlib import Path

import numpy as np

D = Path("/home/smarton/fasth3/data/t1586/out")
W, H = 1344, 768
FR = W * H * 3 // 2
PAIRS = [(kind, seed, arm) for kind, seed in (("hex4s-n243-f8-a", 44), ("hmos-n243-f8-t", 42), ("hmos-n243-f8-t", 43))
         for arm in ("L", "A")]


def path(clip, seed, arm):
    run = "splithf2" if arm in "AB" else "splithf1"
    return D / run / "frames" / ("%s-%s-s%d-arm%s.yuv" % (run, clip, seed, arm))


def main(wait_rc):
    while wait_rc and not Path(wait_rc).exists():
        time.sleep(10)
    out = {}
    for clip, seed, arm in PAIRS:
        a, b = path(clip, seed, "S"), path(clip, seed, arm)
        if not (a.exists() and b.exists()):
            print("PSNR_MISSING", clip, seed, arm, flush=True)
            continue
        n = min(a.stat().st_size, b.stat().st_size) // FR
        psnr, sx, sy, sxx, syy, sxy, cnt = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0
        with open(a, "rb") as fa, open(b, "rb") as fb:
            for _ in range(n):
                x = np.frombuffer(fa.read(FR), np.uint8)[: W * H].astype(np.float64)
                y = np.frombuffer(fb.read(FR), np.uint8)[: W * H].astype(np.float64)
                mse = float(np.mean((x - y) ** 2))
                psnr.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
                sx, sy, sxx, syy, sxy, cnt = sx + x.sum(), sy + y.sum(), sxx + (x * x).sum(), syy + (y * y).sum(), sxy + (x * y).sum(), cnt + x.size
        pcc = (sxy - sx * sy / cnt) / np.sqrt((sxx - sx * sx / cnt) * (syy - sy * sy / cnt))
        key = "%s/s%d/arm%s" % ("pic" if "ex4" in clip else "text", seed, arm)
        out[key] = dict(frames=n, psnr_mean=round(float(np.mean(psnr)), 2), psnr_min=round(float(np.min(psnr)), 2),
                        psnr_first8=round(float(np.mean(psnr[:8])), 2), pcc=round(float(pcc), 4))
        print("PSNR", key, json.dumps(out[key]), flush=True)
    Path("/home/smarton/fasth3/data/t1605/psnr.json").write_text(json.dumps(out, indent=1))
    print("PSNR_DONE", len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

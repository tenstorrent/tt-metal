"""Task 1549: rows of job B's partial arms on the ref latent (HiFi4 on the SDPA only, on to_qkv + to_out only, on
ff1 + ff2 only), beside served and all-HiFi4, from the raw yuv (no x264): mean luma against served, the fit over the
served level, and the flicker of the text and leaves windows over frames 24-106 (post1549.win_flick's formula)."""
import json
import sys
from pathlib import Path

import numpy as np

W, H = 1344, 768
O, B = Path("/home/smarton/fasth3/data/t1549/out/O"), Path("/home/smarton/fasth3/data/t1549/out/B")
ARMS = {"served": O / "ref-off.yuv", "hifi4": O / "ref-default.yuv", "sdpa": B / "ref-sdpa.yuv", "attn": B / "ref-attn.yuv", "ff": B / "ref-ff.yuv"}  # fmt: skip
WINS = {"text": (1150, 300, 192), "leaves": (0, 270, 192), "wall": (480, 256, 192)}


def luma(path):
    return np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)[:, :H].astype(np.float32)


def flick(y, win, lo=24, hi=107):
    x0, y0, s = win
    w = y[lo:hi, y0 : y0 + s, x0 : x0 + s]
    d = w[1:] - w[:-1]
    return float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())


def lap_var(y, lo=24, hi=107):
    f = y[lo:hi]
    lap = f[:, 1:-1, 1:-1] * 4 - f[:, :-2, 1:-1] - f[:, 2:, 1:-1] - f[:, 1:-1, :-2] - f[:, 1:-1, 2:]
    return float(lap.var((1, 2)).mean())


served = luma(ARMS["served"])
rows = {}
for name, path in ARMS.items():
    y = luma(path)
    d = y - served
    x = served.ravel() - 128.0
    slope, icpt = np.polyfit(x[::7], d.ravel()[::7], 1) if name != "served" else (0.0, 0.0)
    rows[name] = {"dY": float(d.mean()), "dY_24_106": float(d[24:107].mean()), "abs_dY": float(np.abs(d).mean()), "fit_a": float(icpt),
                  "fit_b": float(slope), "sharp": lap_var(y), **{k: flick(y, w) for k, w in WINS.items()}}  # fmt: skip
base, full = rows["served"], rows["hifi4"]
for name, r in rows.items():
    r["share_of_dY"] = r["dY"] / full["dY"] if name != "served" else 0.0
    for k in WINS:
        r[k + "_ratio"] = r[k] / base[k]
    print(name, json.dumps({k: round(v, 4) for k, v in r.items()}))
Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))

"""task 1424: PSNR and PCC of the luma of raw clips of the same token between labels (raw yuv420 frames, no encode)."""
import json
import sys

import numpy as np

R = "/home/smarton/fasth3/data/t1424/out"
W, H = 1344, 768


def luma(label, token):
    j = json.load(open(f"{R}/{label}/{label}-{token}.json"))
    n, hh, w = j["raw"]["shape"]
    a = np.memmap(f"{R}/{label}/{label}-{token}.yuv", dtype=np.uint8, mode="r", shape=(n, hh, w))
    return a[:, :H, :].astype(np.float32)


def row(a, b):
    out = {}
    for name, sl in (("all", slice(None)), ("f0-8", slice(0, 9)), ("f8-24", slice(8, 25)), ("f24-106", slice(24, 107))):
        x, y = a[sl], b[sl]
        mse = float(((x - y) ** 2).mean())
        pcc = float(np.corrcoef(x.ravel()[::7], y.ravel()[::7])[0, 1])
        out[name] = [round(10 * np.log10(255.0**2 / max(mse, 1e-9)), 2), round(pcc, 4)]
    return out


pairs = [p.split("~") for p in sys.argv[1].split(",")]
for token in sys.argv[2].split(","):
    ys = {}
    for a, b in pairs:
        for l in (a, b):
            if l not in ys:
                ys[l] = luma(l, token)
        print(json.dumps({"token": token, "pair": f"{a}~{b}", "psnr_pcc": row(ys[a], ys[b])}), flush=True)

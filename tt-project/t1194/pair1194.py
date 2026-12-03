"""pair1194.py: first-pass PSNR and PCC between the stills of two clips at frames 0, 8, 24 (decoded served export):
each adapter's CPU clip against its device twin, and LightX2V against HyperFlow on each side for scale. Luma (BT.601 of
the RGB stills) over the whole frame and over the rule's three windows. Support for the wake's read, not part of the
rule. Reads stills/*.png only, writes one JSON to --out. Run with -I."""
import argparse, json, pathlib
import numpy as np
from PIL import Image

WINDOWS = {"whole frame": None, "sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}
PAIRS = [("HyperFlow, CPU against twin", "cpu-hyperflow-8fwd", "twin-hyperflow-8fwd"),
         ("LightX2V, CPU against twin", "cpu-lightx2v-4fwd", "twin-lightx2v-4fwd"),
         ("CPU, LightX2V against HyperFlow", "cpu-lightx2v-4fwd", "cpu-hyperflow-8fwd"),
         ("twin, LightX2V against HyperFlow", "twin-lightx2v-4fwd", "twin-hyperflow-8fwd")]


def gray(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


a = argparse.ArgumentParser(); a.add_argument("--stills", required=True); a.add_argument("--out", required=True); a = a.parse_args()
st = pathlib.Path(a.stills); res = {}
for label, x, y in PAIRS:
    for f in (0, 8, 24):
        A = gray(st / f"{x}.f{f:03d}.png"); B = gray(st / f"{y}.f{f:03d}.png"); row = {}
        for wn, w in WINDOWS.items():
            p, q = (A, B) if w is None else (A[w[1]:w[1] + w[2], w[0]:w[0] + w[2]], B[w[1]:w[1] + w[2], w[0]:w[0] + w[2]])
            mse = float(((p - q) ** 2).mean())
            row[wn] = {"psnr_db": round(10 * np.log10(255 ** 2 / mse), 2) if mse > 0 else None,
                       "pcc": round(float(np.corrcoef(p.ravel(), q.ravel())[0, 1]), 4), "mean difference": round(float((p - q).mean()), 2)}
        res[f"{label}, frame {f}"] = row
        print(f"{label}, frame {f}: " + "; ".join(f"{k} {v['psnr_db']} dB pcc {v['pcc']} mean {v['mean difference']:+}" for k, v in row.items()))
pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")

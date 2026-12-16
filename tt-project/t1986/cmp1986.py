"""Task 1986: the device's audio latents of this job beside the authors' (task 1940's records). numpy only.
python3 cmp1986.py <job out dir> <authors rec dir>  -> one JSON line per saved stage file."""
import json, sys
from pathlib import Path
import numpy as np

out, rec = Path(sys.argv[1]), Path(sys.argv[2])
auth = {k: np.load(rec / f"{k}-latent-audio.npy").astype(np.float64) for k in ("p1", "p2")}
noise = np.load(rec / "p1-noise-audio.npy").astype(np.float64)


def lay(a):  # device rows [2*405, 32] -> the authors' [1, 32, 2, 405]
    return a.reshape(2, 405, 32).transpose(2, 0, 1)[None]


def pcc(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-30))


for f in sorted(out.glob("*audio*.npy")):
    a = np.load(f)
    if a.ndim != 2 or a.shape != (810, 32):
        print(json.dumps({"file": f.name, "shape": list(a.shape), "skip": "not [810, 32]"})); continue
    x = lay(a.astype(np.float64)); r = {"file": f.name, "std": round(float(x.std()), 4)}
    r["noise_max_abs_diff"] = float(np.abs(x - noise).max())
    for k, y in auth.items():
        s = float((x * y).sum() / (x * x).sum())  # least-squares scale of the device rows onto the authors'
        r[f"pcc_{k}"] = round(pcc(x, y), 4); r[f"scale_{k}"] = round(s, 4); r[f"std_{k}"] = round(float(y.std()), 4)
    print(json.dumps(r))

"""Peak, clipping share, noise floor (5th percentile of 50 ms frame RMS, dBFS), loudness (RMS dBFS) of wav/*.npy tracks. python -I extra1946.py <label dir> <out.jsonl>"""
import json, sys
from pathlib import Path
import numpy as np
d, out = Path(sys.argv[1]), sys.argv[2]
with open(out, "w") as f:
    for p in sorted((d / "wav").glob("*.npy")):
        x = np.load(str(p), allow_pickle=False).astype(np.float64)
        x = x.mean(axis=0) if x.ndim == 2 else x
        n = 1600
        fr = x[: x.size // n * n].reshape(-1, n)
        r = np.sqrt((fr ** 2).mean(axis=1)) + 1e-9
        db = lambda v: round(float(20 * np.log10(v + 1e-9)), 1)
        f.write(json.dumps({"name": p.stem, "peak": round(float(np.abs(x).max()), 4), "clip_share": float((np.abs(x) >= 0.999).mean()),
                            "rms_dbfs": db(np.sqrt((x ** 2).mean())), "floor_dbfs": db(np.percentile(r, 5)), "dur_s": round(x.size / 32000, 2)}) + "\n")

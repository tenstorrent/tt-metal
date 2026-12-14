# clip1808.py <results dir>: per track the share of samples at full scale (|x| >= 0.999), the peak and the rms.
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
for sa in ("vref/b", "vfl/bt", "vpic/a2", "vfl/at", "sheet/sm"):
    for s in (42, 43, 44):
        p = D / "out" / sa / f"s{s}" / "audio.npy"
        if not p.exists():
            continue
        a = np.load(p, allow_pickle=False).astype(np.float32)
        print(json.dumps({"arm": sa.split("/")[1], "seed": s, "clipped_pct": round(100.0 * float((np.abs(a) >= 0.999).mean()), 4),
                          "peak": round(float(np.abs(a).max()), 3), "rms": round(float(np.sqrt((a * a).mean())), 3)}))

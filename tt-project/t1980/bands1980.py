"""Task 1980: energy above 4/8/12 kHz, peak and samples at full scale of wav / m4a files (decoded by ffmpeg)."""
import subprocess, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from export1980 import one, rows, RATE
def dec(p):
    b = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", p, "-vn", "-f", "s16le", "-ar", str(RATE),
                        "-ac", "2", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, "<i2").reshape(-1, 2).T.astype(np.float64) / 32768.0
ref = None
for p in sys.argv[1:]:
    if p.startswith("ref="):
        ref = dec(p[4:]); continue
    a = dec(p)
    r = one(a)
    if ref is not None:
        r.update({k: v for k, v in rows(ref, a).items() if k.startswith("corr") or k in ("resid_db", "lag_samples")})
    print(p.split("/")[-1], r)

"""sound1386b.py <out.json> <name>=<wave.aud.npy> ...   (task #1386)

Sound rows of each clip from the job's own wave (float32, channels x samples, 32 kHz), for both arms alike: its own
quality, not similarity. Integrated loudness and true peak from ffmpeg's ebur128 filter; sample peak, samples at or
over 0.999 of full scale (clipped), share of 50 ms windows under -60 dBFS (silent), whole-clip RMS."""
import json
import re
import subprocess
import sys

import numpy as np

SR = 32000


def rows(path):
    w = np.load(path).astype(np.float32)
    if w.ndim == 1:
        w = w[None]
    mono = w.mean(0)
    n = len(mono) // (SR // 20) * (SR // 20)
    win = mono[:n].reshape(-1, SR // 20)
    rms = np.sqrt((win.astype(np.float64) ** 2).mean(1))
    d = {"channels": int(w.shape[0]), "seconds": round(w.shape[1] / SR, 3), "nonfinite": int((~np.isfinite(w)).sum()),
         "sample_peak_dbfs": round(float(20 * np.log10(max(np.abs(w).max(), 1e-9))), 2),
         "clipped_samples": int((np.abs(w) >= 0.999).sum()),
         "silent_share": round(float((20 * np.log10(np.maximum(rms, 1e-9)) < -60).mean()), 4),
         "rms_dbfs": round(float(20 * np.log10(max(np.sqrt((w.astype(np.float64) ** 2).mean()), 1e-9))), 2)}
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SR), "-ac", str(w.shape[0]), "-i", "-",
                        "-af", "ebur128=peak=true", "-f", "null", "-"], input=np.ascontiguousarray(w.T).tobytes(), capture_output=True)
    t = p.stderr.decode(errors="replace")
    t = t[t.rfind("Summary:"):] if "Summary:" in t else ""
    m = re.search(r"I:\s+(-?[\d.]+) LUFS", t)
    d["integrated_lufs"] = float(m.group(1)) if m else None
    m = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", t)
    d["true_peak_dbfs"] = (float(m.group(1)) if m.group(1) != "-inf" else None) if m else None
    m = re.search(r"LRA:\s+(-?[\d.]+) LU", t)
    d["lra_lu"] = float(m.group(1)) if m else None
    return d


def main():
    out = {}
    for a in sys.argv[2:]:
        name, path = a.split("=", 1)
        out[name] = rows(path)
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()

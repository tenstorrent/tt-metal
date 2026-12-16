"""Task 1966: what makes a clip quieter: speech level vs how much of the clip carries sound. python -I loud1966.py <wav dir> ...  (CPU only)
Per clip: gated LUFS (the loudness figure), loudest 400 ms block, share of 400 ms blocks above the -70 LUFS gate and above the relative gate (= speech time),
mean level of the blocks under the relative gate (the sound around the speech), sample peak."""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy import signal
RATE = 32000
def kw(x, fs=RATE):
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = 10 ** (G / 20); w = np.tan(np.pi * f0 / fs); vb = K ** 0.499666774155; a0 = 1 + w / Q + w * w
    sh = (np.array([(K + vb * w / Q + w * w) / a0, 2 * (w * w - K) / a0, (K - vb * w / Q + w * w) / a0]),
          np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    f0, Q = 38.13547087602444, 0.5003270373238773; w = np.tan(np.pi * f0 / fs); a0 = 1 + w / Q + w * w
    hp = (np.array([1, -2, 1.0]), np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    return signal.lfilter(hp[0], hp[1], signal.lfilter(sh[0], sh[1], x))
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.npy")):
        x = np.load(f, allow_pickle=False).astype(np.float64); x = x.mean(axis=0) if x.ndim == 2 else x
        y = kw(x); n, hop = int(0.4 * RATE), int(0.1 * RATE)
        z = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, y.size - n + 1, hop)]); L = -0.691 + 10 * np.log10(z + 1e-12)
        g = z[L > -70]; rel = -0.691 + 10 * np.log10(g.mean()) - 10; sp = L > max(-70, rel)
        o = {"dir": Path(d).name, "clip": f.stem, "lufs": round(float(-0.691 + 10 * np.log10(z[sp].mean())), 2), "loudest_block": round(float(L.max()), 2),
             "speech_share": round(float(sp.mean()), 3), "gate_rel": round(float(rel), 1), "quiet_blocks_mean": round(float(L[~sp & (L > -70)].mean()), 1) if (~sp & (L > -70)).any() else None,
             "peak": round(float(20 * np.log10(np.abs(x).max())), 2), "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)))), 2), "dur": round(x.size / RATE, 2)}
        print(json.dumps(o), flush=True)

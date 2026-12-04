"""Task 1286: the loudness of the first second in both arms, and the fit at the two-sample top (raw waveforms)."""
import numpy as np
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t1253/out/v1t")
db = lambda v: round(float(20 * np.log10(max(float(v), 1e-9))), 1)
for size, sec in (("1344x768", 10), ("768x1344", 10), ("768x768", 8)):
    for arm in ("f8-2p", "f6-eu"):
        a = np.load(R / f"v1t-ex4s-{sec}-{size}-{arm}-s44.aud.npy").astype(np.float64)
        a = a.T if a.shape[0] <= 8 < a.shape[1] else a
        m = np.abs(a).max(1)
        blocks = [db(np.sqrt(np.mean(a[i * 3200 : (i + 1) * 3200] ** 2))) for i in range(10)]
        loud = np.flatnonzero(m >= 0.9) / 32000
        hist = np.histogram(loud, bins=np.arange(0, sec + 1.01, 1.0))[0].tolist()
        print(size, arm, "rms dBFS per 100 ms, first 1 s:", blocks, "| whole", db(np.sqrt(np.mean(a**2))),
              "| peak at", round(float(np.argmax(m)) / 32000, 4), "s | samples >=0.9 per second:", hist)  # fmt: skip
x = np.load(R / "v1t-ex4s-10-1344x768-f8-2p-s44.aud.npy").astype(np.float64)
x = (x.T if x.shape[0] <= 8 < x.shape[1] else x)[:, 0]
i = int(round(0.32128 * 32000))
i = i + int(np.argmax(np.abs(x[i - 2 : i + 3]))) - 2
est = (56 * (x[i - 1] + x[i + 1]) - 28 * (x[i - 2] + x[i + 2]) + 8 * (x[i - 3] + x[i + 3]) - (x[i - 4] + x[i + 4])) / 70
print("two-sample top, left, index", i, "values", np.round(x[i - 4 : i + 5], 4).tolist(), "fit at the clamped one", round(float(est), 4))

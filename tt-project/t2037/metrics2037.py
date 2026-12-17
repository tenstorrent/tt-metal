"""Task 2003: sound rows of a float wave (npy, [2, N] or [N, 2], 32 kHz) or a wav: peak, full-scale count, LUFS,
side against mid (whole, 1-2 kHz, 2-4 kHz), noise floor.  python -I metrics2003.py <label>=<file> ...  -> one `T2003 row {json}` each.
Words understood and voice likeness come from t1966/read1966.py and t1735's measure on the wav files this run writes."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1980")
from export1980 import RATE, band, load, lufs, write_wav  # noqa: E402


def db(x):
    return float(10 * np.log10(x + 1e-20))


def side_mid(a, lo=None, hi=None):
    m, s = (a[0] + a[1]) / 2, (a[0] - a[1]) / 2
    if lo is not None:
        m, s = band(m, lo, hi), band(s, lo, hi)
    return round(db((s**2).sum()) - db((m**2).sum()), 2)


def row(label, path):
    a = load(path)
    if a.shape[0] == 1:
        a = np.vstack([a, a])
    fs = 32767 / 32768
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "x.wav"
        write_wav(w, a)
        lu = lufs(w)
    f = int(0.05 * RATE)
    n = a.shape[1] // f
    fr = 10 * np.log10((a[:, : n * f].mean(0).reshape(n, f) ** 2).mean(1) + 1e-20)
    return {
        "label": label,
        "sec": round(a.shape[1] / RATE, 2),
        "peak_raw": round(float(np.abs(a).max()), 4),
        "peak_dbfs": round(db(np.abs(a).max() ** 2), 2),
        "over_1.0": int((np.abs(a) > 1.0).sum()),
        "at_or_over_full_scale": int((np.abs(a) >= fs).sum()),
        "lufs": lu,
        "side_mid_db": side_mid(a),
        "side_mid_1_2k_db": side_mid(a, 1000, 2000),
        "side_mid_2_4k_db": side_mid(a, 2000, 4000),
        "noise_floor_dbfs": round(float(np.percentile(fr, 10)), 1),
    }


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        lab, p = arg.split("=", 1)
        print("T2003 row", json.dumps(row(lab, p)), flush=True)

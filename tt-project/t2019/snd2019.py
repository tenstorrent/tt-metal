#!/usr/bin/env python3
"""Task 2019: the stereo rows of an arm's pairs (not in task 1971's kit, which reads the mono mix only).

python snd2019.py <arm> [rate]   -> read/<arm>/snd-<arm>.jsonl, one line a pair: per side
  side_mid_db      power of side (L-R)/2 over power of mid (L+R)/2, dB, on the frames with speech: t1981/read1981.py's
                   stereo() (frames whose 100-8000 Hz mid energy is within 25 dB of the 95th percentile)
  side_mid_all_db  the same over every sample
  lr_corr          left / right correlation
  speech_frames    share of the frames counted as speech (a hint only: the words are checked by ear)
A mono track gives nulls. The mono rows (LUFS, peak, clip share, floor) are pic2019.py's (= pic1971.py's)."""
import json
import sys

import numpy as np
from scipy import signal

import lay2019 as lay


def db(v):
    return round(float(10 * np.log10(v + 1e-20)), 2)


def stereo(path, fs):
    x = np.load(str(path), allow_pickle=False).astype(np.float64)
    x = x.reshape(-1, x.shape[-1]) if x.ndim > 2 else x
    if x.ndim == 2 and x.shape[0] > x.shape[1]:
        x = x.T
    if x.ndim != 2 or x.shape[0] != 2:
        return {
            "channels": 1 if x.ndim == 1 else int(x.shape[0]),
            "side_mid_db": None,
            "side_mid_all_db": None,
            "lr_corr": None,
            "speech_frames": None,
        }
    f, _, Z = signal.stft(x, fs=fs, window="hann", nperseg=2048, noverlap=1536, boundary=None, padded=False)
    M = np.abs((Z[0] + Z[1]) / 2) ** 2
    S = np.abs((Z[0] - Z[1]) / 2) ** 2
    e = M[(f >= 100) & (f <= 8000)].sum(axis=0)
    sp = e > np.percentile(e, 95) * 10 ** (-25 / 10)
    m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    return {
        "channels": 2,
        "side_mid_db": db(S[:, sp].mean(axis=1).sum() / M[:, sp].mean(axis=1).sum()),
        "side_mid_all_db": db((s**2).sum() / ((m**2).sum() + 1e-20)),
        "lr_corr": round(float(np.corrcoef(x[0], x[1])[0, 1]), 4) if x[0].std() and x[1].std() else None,
        "speech_frames": round(float(sp.mean()), 3),
    }


def main():
    arm = sys.argv[1]
    fs = int(sys.argv[2]) if len(sys.argv) > 2 else 32000
    out = lay.read_dir(arm) / ("snd-%s.jsonl" % arm)
    lines = []
    for left, right, tag, al, ar, *_ in lay.pairs(arm):
        if al and ar:
            lines.append(json.dumps({"tag": tag, "rate": fs, lay.REF: stereo(al, fs), arm: stereo(ar, fs)}))
    out.write_text("".join(l + "\n" for l in lines))
    print("snd %s: %d pairs" % (out, len(lines)))


if __name__ == "__main__":
    main()

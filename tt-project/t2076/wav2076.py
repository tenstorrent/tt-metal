"""Task 2076: the wavs of the dump job beside job 432's (signal reads, not a listen).

  wav2076.py <out dir of the dump job> <job 432's out dir> <private dir>

Checks that this job's control and coarse wavs are job 432's (sha256, correlation), reads each arm's level and pitch in the
windows where the dense clip has "make", "carrots" and "instantly" (a recognizer located them in the dense clip only; in
another arm the words may sit elsewhere, so the 5.8-8.2 s grid is printed too), and writes listening excerpts.
"""
import hashlib
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

OUT, J432, PRIV = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WIN = {"make": (6.30, 6.58), "carrots": (6.58, 6.92), "instantly": (7.26, 7.94), "5.8-8.2": (5.8, 8.2), "all": (0, 10.1)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    x, sr = sf.read(str(p), always_2d=True)
    return x.astype(np.float64), sr


def corr(a, b):
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-9))


W = {}
for arm in ("control", "coarse", "audio4"):
    p = OUT / f"{arm}-s42.wav"
    if p.exists():
        W[arm] = (read(p), p)
ref = {a: read(J432 / f"{a}-s42.wav") for a in ("control", "coarse")}
for a in ("control", "coarse"):
    if a not in W:
        print(f"{a}: no wav")
        continue
    (x, sr), p = W[a]
    m, r = x.mean(1), ref[a][0].mean(1)
    g = float(m[: len(r)] @ r[: len(m)] / max(r[: len(m)] @ r[: len(m)], 1e-12))
    print(f"{a}: this job {sha(p)[:16]} job 432 {sha(J432 / f'{a}-s42.wav')[:16]} same file {sha(p) == sha(J432 / f'{a}-s42.wav')} "
          f"corr {corr(m, r):.5f} gain {g:.4f} sr {sr} n {len(m)}")
print("arm      | window: level dBFS, voiced share, median f0 Hz, corr with control (mid)")
cm = W["control"][0][0].mean(1) if "control" in W else ref["control"][0].mean(1)
for arm, ((x, sr), p) in W.items():
    m = x.mean(1)
    side = (x[:, 0] - x[:, -1]) / 2
    f0, vf, _ = librosa.pyin(m.astype(np.float32), fmin=70, fmax=500, sr=sr, frame_length=2048, hop_length=480)
    t = np.arange(len(f0)) * 480 / sr
    out = []
    for w, (a, b) in WIN.items():
        s = m[int(a * sr): int(b * sr)]
        k = (t >= a) & (t < b)
        v = vf[k]
        med = float(np.nanmedian(f0[k][v])) if v.any() else float("nan")
        out.append(f"{w}: {db(s):.1f} dB, voiced {v.mean():.2f}, f0 {med:.0f}, corr {corr(s, cm[int(a * sr): int(b * sr)]):.3f}")
    print(f"{arm:8s} | " + " | ".join(out) + f" | side-mid {db(side) - db(m):.1f} dB | peak {np.abs(x).max():.3f}")
    grid = [db(m[int(a * sr): int((a + 0.04) * sr)]) for a in np.arange(6.2, 7.0, 0.04)]
    print(f"{arm:8s} level per 40 ms over 6.20-7.00 s: " + " ".join(f"{g:.0f}" for g in grid))
    vg = [("v" if q else ".") for q in vf[(t >= 6.2) & (t < 7.0)]]
    print(f"{arm:8s} voiced per pitch frame (480 samples) over 6.20-7.00 s: " + "".join(vg))
    sf.write(str(PRIV / f"dump1-{arm}-full.wav"), x, sr, subtype="PCM_16")
    sf.write(str(PRIV / f"dump1-{arm}-5.8-8.2s.wav"), x[int(5.8 * sr): int(8.2 * sr)], sr, subtype="PCM_16")

"""Task 2076: which sound rows carry the width position that differs between the arms, against where the predicted
velocity departs in forward 2; and the level of the dense wav per 0.5 s (where the speech is). CPU only.
  pin2076.py <out/dump1>"""
import sys, wave
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); D = O / "dump"
pc = np.load(D / "control" / "c0-layout-position_ids.npy"); pk = np.load(D / "coarse" / "c0-layout-position_ids.npy")
ac = np.load(D / "control" / "c0-layout-audio_indices.npy"); ak = np.load(D / "coarse" / "c0-layout-audio_indices.npy")
print("audio index shapes", ac.shape, ak.shape, "first/last", ac[:3], ac[-3:], "|", ak[:3], ak[-3:])
qc, qk = pc[ac], pk[ak]
print("control sound rows 0-3:", qc[:4].tolist()); print("control rows 508-512:", qc[508:513].tolist()); print("control last 3:", qc[-3:].tolist())
dw = np.abs(qc[:, 2] - qk[:, 2]) > 0
runs = []; s = None
for i, d in enumerate(dw.tolist() + [False]):
    if d and s is None: s = i
    if not d and s is not None: runs.append((s, i - 1)); s = None
print("runs of rows whose width differs (row index in the 1320 sound rows):", runs[:12], "count", len(runs))
print("time coordinate of rows 0, 509, 510, 1319:", qc[0, 0], qc[509, 0], qc[510, 0], qc[1319, 0], "| distinct time values", len(np.unique(qc[:, 0])))
t = qc[-810:, 0]; print("target rows: time coordinate first 6", t[:6].tolist(), "last 3", t[-3:].tolist())
tv = qc[:510, 0]; print("voice rows: time coordinate first 6", tv[:6].tolist(), "last 3", tv[-3:].tolist())
with wave.open(str(O / "control-s42.wav")) as w:
    n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).astype(np.float64).mean(1) / 32768
print("control wav level dBFS per 0.5 s:", " ".join(f"{20 * np.log10(np.sqrt((x[i:i + sr // 2] ** 2).mean()) + 1e-9):.0f}" for i in range(0, len(x) - sr // 4, sr // 2)))
fa = np.load(D / "control" / "c0-final-audio.npy")[-810:].astype(np.float64); fb = np.load(D / "coarse" / "c1-final-audio.npy")[-810:].astype(np.float64)
print("final sound latent corr coarse-control per 0.5 s:", " ".join(f"{np.corrcoef(fa[s:s + 40].ravel(), fb[s:s + 40].ravel())[0, 1]:.2f}" for s in range(0, 800, 40)))
fd = np.load(D / "audio4" / "c1-final-audio.npy")[-810:].astype(np.float64)
print("final sound latent corr audio4-control per 0.5 s:", " ".join(f"{np.corrcoef(fa[s:s + 40].ravel(), fd[s:s + 40].ravel())[0, 1]:.2f}" for s in range(0, 800, 40)))

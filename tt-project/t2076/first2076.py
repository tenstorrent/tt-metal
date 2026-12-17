#!/usr/bin/env python3
"""Task 2076: listening excerpts 4.20-8.65 s (raw int16 samples, no processing), one spectrogram picture of that span
with pitch and energy tracks for both arms, and the energy rows over the 'make' window. Signal reads, not a listen."""
import json, sys, wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa

S = "/home/smarton/fasth3/data/t2069/out/coarse1"
P = "/home/smarton/fasth3/private/t2076-c2s-speech"
T0, T1 = 4.20, 8.65
ARMS = [("dense", "control-s42"), ("coarse", "coarse-s42")]

def read(path):
    with wave.open(path) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
        params = w.getparams()
    return sr, ch, np.frombuffer(raw, dtype="<i2").reshape(-1, ch), params

rows = {}
fig, axes = plt.subplots(4, 1, figsize=(22, 14), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.2, 1.2]})
tracks = {}
for i, (arm, name) in enumerate(ARMS):
    sr, ch, x, params = read(f"{S}/{name}.wav")
    a, b = int(round(T0 * sr)), int(round(T1 * sr))
    with wave.open(f"{P}/listen-4.20-8.65s-{arm}-raw.wav", "wb") as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(x[a:b].astype("<i2").tobytes())
    mid = x.astype(np.float64).mean(axis=1) / 32768.0
    seg = mid[a:b]
    D = librosa.stft(seg, n_fft=1024, hop_length=64, win_length=256)
    db = 20 * np.log10(np.abs(D) + 1e-6)
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    keep = f <= 8000
    t = T0 + np.arange(db.shape[1]) * 64 / sr
    axes[i].imshow(db[keep], origin="lower", aspect="auto", extent=[t[0], t[-1], 0, 8000], vmin=-70, vmax=10, cmap="magma")
    axes[i].set_ylabel(f"{arm} Hz")
    f0, vf, _ = librosa.pyin(seg, fmin=60, fmax=600, sr=sr, frame_length=2048, hop_length=160)
    tf = T0 + np.arange(len(f0)) * 160 / sr
    hop = 160
    e = np.array([np.sqrt(np.mean(seg[k:k + 400] ** 2) + 1e-12) for k in range(0, len(seg) - 400, hop)])
    te = T0 + np.arange(len(e)) * hop / sr
    tracks[arm] = (tf, f0, te, 20 * np.log10(e))
    rows[arm] = {"sr": sr, "channels": ch, "excerpt_samples": int(b - a),
                 "f0_median_hz": float(np.nanmedian(f0)), "voiced_share": float(np.mean(~np.isnan(f0)))}
    # energy per 20 ms over 6.20-7.00 s (make / carrots)
    grid = []
    for s in np.arange(6.20, 7.00, 0.02):
        k0, k1 = int(round(s * sr)), int(round((s + 0.02) * sr))
        grid.append(round(float(20 * np.log10(np.sqrt(np.mean(mid[k0:k1] ** 2)) + 1e-9)), 1))
    rows[arm]["dbfs_20ms_6.20_7.00"] = grid
for arm, c in (("dense", "tab:blue"), ("coarse", "tab:red")):
    tf, f0, te, e = tracks[arm]
    axes[2].plot(tf, f0, ".", ms=3, color=c, label=arm)
    axes[3].plot(te, e, color=c, lw=1, label=arm)
axes[2].set_ylabel("F0 Hz"); axes[2].legend(loc="upper right"); axes[2].set_ylim(60, 600)
axes[3].set_ylabel("RMS dBFS"); axes[3].legend(loc="upper right"); axes[3].set_ylim(-70, 0)
axes[3].set_xlabel("seconds in the clip")
for ax in axes:
    ax.set_xticks(np.arange(4.2, 8.7, 0.1), minor=True)
    ax.grid(axis="x", which="both", alpha=0.25)
fig.suptitle("job 432, mid channel, 4.20-8.65 s: dense (top) and C2S coarse-only (second); F0 and energy tracks")
fig.tight_layout()
fig.savefig(f"{P}/spec-4.20-8.65s-both-arms.png", dpi=80)
json.dump(rows, open("/home/smarton/fasth3/data/t2076/saved/first2076.json", "w"), indent=1)
for arm in rows:
    print(arm, {k: v for k, v in rows[arm].items()})

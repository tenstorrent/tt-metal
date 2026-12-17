"""Task 2073: the same words of several clips as spectrogram panels in one picture (a signal read, not a listen).

Usage: win2073.py <out.png> <title> <label>=<wav>:<t0>:<t1> ...
Each panel: mid channel (L+R)/2, 0-8 kHz, dB under the panel's own peak (70 dB range), time in the clip's seconds.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def panel(ax, label, path, t0, t1):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    a, b = int(t0 * sr), min(len(x), int(t1 * sr))
    mid = x[a:b].mean(axis=1)
    n, hop = 1024, 128
    win = np.hanning(n)
    frames = [mid[i : i + n] * win for i in range(0, max(1, len(mid) - n), hop)]
    mag = np.abs(np.fft.rfft(np.array(frames), axis=1)).T
    db = 20 * np.log10(mag / (mag.max() + 1e-12) + 1e-7)
    top = int(8000 * n / sr)
    ax.imshow(db[:top], origin="lower", aspect="auto", cmap="magma", vmin=-70, vmax=0, extent=[t0, t1, 0, 8])
    peak = float(np.abs(x[a:b]).max())
    ax.set_title(f"{label}  [{t0:.2f}-{t1:.2f} s, peak {peak:.2f}]", fontsize=9, loc="left")
    ax.set_ylabel("kHz", fontsize=8)
    ax.tick_params(labelsize=7)


def main():
    out, title, items = sys.argv[1], sys.argv[2], sys.argv[3:]
    fig, axes = plt.subplots(len(items), 1, figsize=(11, 2.1 * len(items)), squeeze=False)
    for ax, item in zip(axes[:, 0], items):
        label, rest = item.split("=", 1)
        path, t0, t1 = rest.rsplit(":", 2)
        panel(ax, label, path, float(t0), float(t1))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()

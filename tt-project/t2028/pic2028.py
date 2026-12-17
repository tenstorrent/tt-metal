"""Task 2028: one picture per clip: waveform and spectrogram of left, right, mid (L+R)/2 and side (L-R)/2.
Task 2001's picture with the time axis of Harry's clip (5 s: 124 frames at 24 fps = 5.17 s; the axis ends at T_MAX).

python pic2028.py <out.png> <title> <sound: channels x samples .npy, or .wav> [rate of the .npy, default 32000]
Run on blx04 only as: tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t2028/pic2028.py ...

Every picture has the same scales, so two pictures can be laid side by side:
  time 0..T_MAX s on one shared axis, waveform -1..+1 of full scale, spectrogram 0..16 kHz and DB_LO..DB_HI dB re full
  scale (a full-scale sine reads 0 dB), Hann NFFT / HOP at RATE (a .wav at another rate is resampled to RATE first),
  figure FIG inches at DPI. A mono source is drawn as left = right = mid, side = 0.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

RATE = 32000
NFFT, HOP = 1024, 256
T_MAX = 5.5
F_MAX = 16000
DB_LO, DB_HI = -120.0, -20.0
FIG, DPI = (18, 11), 100


def load(path, rate):
    if path.endswith(".npy"):
        x = np.load(path, allow_pickle=False).astype(np.float64)
        x = np.squeeze(x)
        x = x[None] if x.ndim == 1 else x
        x = x.T if x.shape[0] > x.shape[1] else x
        native = rate
    else:
        import soundfile as sf

        x, native = sf.read(path, always_2d=True)
        x = x.T.astype(np.float64)
    if native != RATE:
        x = signal.resample_poly(x, RATE, native, axis=1)
    return x, native


def dbfs(v):
    return 20 * np.log10(v + 1e-12)


def main():
    out, title, path = sys.argv[1:4]
    x, native = load(path, int(sys.argv[4]) if len(sys.argv) > 4 else RATE)
    mono = x.shape[0] == 1
    left, right = x[0], x[0] if mono else x[1]
    rows = [("left", left), ("right", right), ("mid (L+R)/2", (left + right) / 2), ("side (L-R)/2", (left - right) / 2)]
    t = np.arange(left.size) / RATE

    fig = plt.figure(figsize=FIG, dpi=DPI)
    grid = fig.add_gridspec(4, 3, width_ratios=[1, 1, 0.02], left=0.05, right=0.955, top=0.93, bottom=0.06, hspace=0.12, wspace=0.12)
    first = None
    for i, (name, y) in enumerate(rows):
        a = fig.add_subplot(grid[i, 0], sharex=first)
        first = first or a
        a.plot(t, y, lw=0.4, color="#1f4e79", rasterized=True)
        a.set_ylim(-1.0, 1.0)
        a.set_yticks([-1, -0.5, 0, 0.5, 1])
        a.grid(True, lw=0.3, alpha=0.5)
        a.set_ylabel(name)
        note = f"peak {dbfs(np.abs(y).max()):.1f} dBFS, rms {dbfs(np.sqrt(np.mean(y ** 2))):.1f} dBFS" if np.abs(y).max() > 0 else "no signal"
        a.text(0.995, 0.96, note,
               transform=a.transAxes, ha="right", va="top", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        b = fig.add_subplot(grid[i, 1], sharex=first)
        f, tt, Z = signal.stft(y, fs=RATE, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
        img = b.imshow(dbfs(2 * np.abs(Z)), origin="lower", aspect="auto", cmap="magma", vmin=DB_LO, vmax=DB_HI, interpolation="nearest",
                       extent=(tt[0] - HOP / 2 / RATE, tt[-1] + HOP / 2 / RATE, 0, (f[-1] + f[1] / 2) / 1000))
        b.set_ylim(0, F_MAX / 1000)
        b.set_yticks([0, 2, 4, 8, 12, 16])
        b.set_ylabel(f"{name}, kHz")
        for ax in (a, b):
            ax.tick_params(labelbottom=i == 3)
            if i == 3:
                ax.set_xlabel("time, s")
        if i == 0:
            a.set_title("waveform, full scale = 1.0", fontsize=10)
            b.set_title(f"spectrogram, Hann {NFFT} / hop {HOP} at {RATE} Hz", fontsize=10)
    first.set_xlim(0, T_MAX)
    first.set_xticks(np.arange(0, T_MAX + 0.01, 0.5))
    fig.colorbar(img, cax=fig.add_subplot(grid[:, 2]), label="dB re full scale")
    src = f"{left.size / RATE:.2f} s, {'mono source' if mono else 'stereo'}, {native} Hz" + ("" if native == RATE else f" drawn at {RATE} Hz")
    fig.suptitle(f"{title}   |   {src}   |   same scales in every picture", fontsize=13, y=0.975)
    fig.savefig(out, dpi=DPI)
    print(f"pic2028: {out}: {x.shape[0]} channel(s), {left.size} samples at {RATE} Hz, source rate {native}")


if __name__ == "__main__":
    main()

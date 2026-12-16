"""Task 1985: candidate post-filters for the distilled recipes' speech, files only (no tree change, nothing at serving).
The two arms as an export step would run them, in-process on the raw vocoder waveform (float, 2 x samples) before the encode.
  side_cut(x, fs): arm A. M = (L+R)/2, S = (L-R)/2; the 150 Hz-5 kHz band of S is removed with a zero-phase mask on the
      whole clip's spectrum (raised-cosine edges inside the band, 150-200 Hz and 4.5-5 kHz), so L' = L - c, R' = R + c with
      c = band(S): outside the band L and R are the input, inside it both are M.
  mono(x): arm B. L' = R' = M.
  side_scale(x, fs, gain): arm C (only made when asked): the band of S scaled by `gain` instead of removed.
python arms1985.py make <out dir> <label>=<file.npy>...   -> <out dir>/<label>--{raw,sidecut,mono}.npy and each channel alone
python arms1985.py time <file.npy> [runs]                  -> one JSON line: median ms of each arm on one thread
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft

LO, HI, WLO, WHI = 150.0, 5000.0, 50.0, 500.0


def band_mask(n, fs):
    """1 inside the cut band, 0 outside 150 Hz-5 kHz; raised-cosine edges lie inside the band."""
    f = sfft.rfftfreq(n, 1.0 / fs)
    up = lambda v: 0.5 - 0.5 * np.cos(np.pi * np.clip(v, 0.0, 1.0))
    return (up((f - LO) / WLO) * (1.0 - up((f - (HI - WHI)) / WHI))).astype(np.float32)


def side_band(x, fs):
    n = x.shape[1]; N = sfft.next_fast_len(n + fs // 5, real=True)  # 0.2 s of zeros: the mask's ringing does not wrap
    s = (x[0] - x[1]) * 0.5
    return sfft.irfft(sfft.rfft(s, N, workers=1) * band_mask(N, fs), N, workers=1)[:n].astype(x.dtype)


def side_cut(x, fs):
    c = side_band(x, fs)
    return np.stack([x[0] - c, x[1] + c])


def side_scale(x, fs, gain):
    c = side_band(x, fs) * (1.0 - gain)
    return np.stack([x[0] - c, x[1] + c])


def mono(x):
    m = (x[0] + x[1]) * 0.5
    return np.stack([m, m])


def load(f):
    x = np.squeeze(np.load(f, allow_pickle=False)); x = x.T if x.shape[0] > x.shape[1] else x
    assert x.shape[0] == 2, x.shape
    return x


def main():
    if sys.argv[1] == "make":
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); fs = 32000
        for a in sys.argv[3:]:
            label, f = a.split("=", 1); x = load(f).astype(np.float32)
            arms = {"raw": x} if label.startswith("full-h3") else {"raw": x, "sidecut": side_cut(x, fs), "mono": mono(x)}
            for k, y in arms.items():
                np.save(out / f"{label}--{k}.npy", y)
                if k != "mono" and not label.startswith("full-h3"):
                    np.save(out / f"{label}--{k}-left.npy", y[0]); np.save(out / f"{label}--{k}-right.npy", y[1])
            print("made", label, list(arms), x.shape, x.dtype, flush=True)
    elif sys.argv[1] == "time":
        x = load(sys.argv[2]).astype(np.float32); runs = int(sys.argv[3]) if len(sys.argv) > 3 else 20; fs = 32000
        # the whole vocoder output of a 10 s clip (10.1 s; serving cuts it to the video afterwards)
        r = {"samples": int(x.shape[1]), "dtype": str(x.dtype), "runs": runs, "threads": os.environ.get("OMP_NUM_THREADS"), "load1_before": os.getloadavg()[0]}
        for name, fn in (("sidecut", lambda: side_cut(x, fs)), ("mono", lambda: mono(x))):
            fn(); t = []
            for _ in range(runs):
                t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1e3)
            r[name + "_ms_median"] = round(float(np.median(t)), 3); r[name + "_ms_min"] = round(min(t), 3); r[name + "_ms_max"] = round(max(t), 3)
        r["load1_after"] = os.getloadavg()[0]; r["cpus"] = sorted(os.sched_getaffinity(0))[:4]
        print("TIME " + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()

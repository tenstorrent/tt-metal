#!/usr/bin/env python3
"""17-frame period measure on a raw yuv420p clip (task 2075).

For a static region: take the temporal median of luma, keep the top 15% pixels by spatial
gradient magnitude of that median, and per frame t give the RMS over those pixels of the temporal
second difference y[t-1] - 2*y[t] + y[t+1].  Report the largest peaks and the autocorrelation of
that series at the given lags.
"""
import argparse, json, sys
import numpy as np

REGIONS = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}


def load_luma(path, w, h, n=None):
    fs = w * h * 3 // 2
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    total = mm.size // fs
    n = total if n is None else min(n, total)
    return np.stack([np.asarray(mm[i * fs : i * fs + w * h]).reshape(h, w) for i in range(n)])


def series(y, region, top=0.15):
    x0, x1, y0, y1 = region
    r = y[:, y0:y1, x0:x1].astype(np.float32)
    med = np.median(r, axis=0)
    gy, gx = np.gradient(med)
    g = np.hypot(gx, gy)
    mask = g >= np.quantile(g, 1 - top)
    d2 = r[:-2] - 2 * r[1:-1] + r[2:]
    s = np.sqrt((d2[:, mask] ** 2).mean(axis=1))
    return np.concatenate([[0.0], s, [0.0]])  # index = frame number t


def plain(y, region):
    """Mean abs temporal second difference over all pixels of the region, at frames 17k and at the others, and their
    ratio (the seam ratio: the 3-frame second difference at seam frames over non-seam frames)."""
    x0, x1, y0, y1 = region
    r = y[:, y0:y1, x0:x1].astype(np.float32)
    d = np.abs(r[:-2] - 2 * r[1:-1] + r[2:]).mean(axis=(1, 2))  # frame t = index + 1
    t = np.arange(1, 1 + d.size)
    a, b = float(d[t % 17 == 0].mean()), float(d[t % 17 != 0].mean())
    return {"d2_17k": round(a, 3), "d2_other": round(b, 3), "seam_ratio": round(a / max(b, 1e-6), 3)}


def lagcorr(s, lag):
    a = s[1:-1]
    a = a - a.mean()
    if lag >= a.size:
        return float("nan")
    return float((a[:-lag] * a[lag:]).sum() / np.sqrt((a[:-lag] ** 2).sum() * (a[lag:] ** 2).sum()))


def fold(s, period):
    a = s[1:-1]
    idx = np.arange(1, 1 + a.size) % period
    return [round(float(a[idx == k].mean()), 3) for k in range(period)]


def measure(path, w, h, lags=(8, 16, 17, 18, 24, 34), npk=14, regions=REGIONS, n=None):
    y = load_luma(path, w, h, n)
    out = {"path": path, "frames": int(y.shape[0])}
    for name, reg in regions.items():
        s = series(y, reg)
        order = np.argsort(s)[::-1][:npk]
        peaks = sorted(int(i) for i in order)
        base = float(np.median(s[1:-1]))
        out[name] = {
            "peaks": peaks,
            "peaks_on_17": sum(1 for p in peaks if p % 17 == 0),
            "peak_mean": round(float(s[order].mean()), 3),
            "median": round(base, 3),
            "ratio": round(float(s[order].mean()) / max(base, 1e-6), 2),
            "lag": {str(l): round(lagcorr(s, l), 3) for l in lags},
            "fold17": fold(s, 17),
            **plain(y, reg),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("yuv", nargs="+")
    ap.add_argument("--size", default="1344x768")
    ap.add_argument("--frames", type=int, help="use only the first N frames")
    ap.add_argument("--brief", action="store_true", help="one short line per region")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    for p in a.yuv:
        m = measure(p, w, h, n=a.frames)
        if not a.brief:
            print(json.dumps(m))
            continue
        for k in REGIONS:
            v = m[k]
            print(
                f"{p.split('/')[-1][:34]:34s} {m['frames']:3d}f {k:4s} on17 {v['peaks_on_17']:2d}/14 lag17 {v['lag']['17']:6.3f} "
                f"lag16 {v['lag']['16']:6.3f} d2@17k {v['d2_17k']:6.3f} other {v['d2_other']:6.3f} seam_ratio {v['seam_ratio']:5.2f}"
            )

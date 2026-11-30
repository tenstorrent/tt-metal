#!/usr/bin/env python3
"""shimsum1029.py SERIES.jsonl OUT.json: summary of two shimser.py series (device clip first, torch clip second).

Peaks are local maxima at least 1.15 times the mean of their two neighbours; spike positions are the device's.
"""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
dev, ref = (np.array(r["sh"], dtype=np.float64) for r in rows[:2])
n = min(len(dev), len(ref)); dev, ref = dev[:n], ref[:n]


def peaks(s):
    return [i for i in range(1, len(s) - 1) if s[i] > s[i - 1] and s[i] > s[i + 1] and s[i] >= 1.15 * (s[i - 1] + s[i + 1]) / 2]


pd, pr = peaks(dev), peaks(ref)
mask = np.zeros(n, bool); mask[pd] = True
gaps = np.diff(pd)
spacing = {str(int(g)): int((gaps == g).sum()) for g in sorted(set(gaps.tolist()))}
over = lambda s, p: float(np.median([s[i] / ((s[i - 1] + s[i + 1]) / 2) for i in p])) if p else None
out = {
    "clips": [r["clip"] for r in rows[:2]], "pairs": n, "device_peaks": len(pd), "torch_peaks": len(pr),
    "shared_peaks": len(set(pd) & set(pr)), "spacing": spacing,
    "spike_median_x1000": {"device": round(float(np.median(dev[mask])) * 1000, 1), "torch": round(float(np.median(ref[mask])) * 1000, 1)},
    "between_median_x1000": {"device": round(float(np.median(dev[~mask])) * 1000, 1), "torch": round(float(np.median(ref[~mask])) * 1000, 1)},
    "spike_over_neighbours": {"device": round(over(dev, pd), 2), "torch": round(over(ref, pr), 2) if pr else None},
    "device_over_torch": {"spikes": round(float(np.median(dev[mask] / ref[mask])), 2), "between": round(float(np.median(dev[~mask]) / np.median(ref[~mask])), 2)},
    "series_corr": round(float(np.corrcoef(dev, ref)[0, 1]), 3),
    "device_peak_frames": pd, "torch_peak_frames": pr,
}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out))

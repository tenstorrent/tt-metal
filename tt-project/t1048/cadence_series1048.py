#!/usr/bin/env python3
"""t1048: the per-transition change of pixel-size detail of a clip (whole frame), and where its weak transitions sit.
  cadence_series1048.py label=clip ...   (python -I)"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from cadence1048 import frames, detail

for spec in sys.argv[1:]:
    label, path = spec.split("=", 1)
    f = frames(path)
    prev, d = None, []
    for i in range(len(f)):
        cur = detail(f[i])
        if prev is not None:
            d.append(float(np.sqrt(((cur - prev) ** 2).mean())))
        prev = cur
    d = np.array(d)
    med = np.array([np.median(d[max(0, t - 4):t + 5]) for t in range(len(d))])
    weak = [t for t in range(len(d)) if d[t] < 0.8 * med[t]]
    print(label, "transitions", len(d), "median", round(float(np.median(d)), 2))
    print("  series:", " ".join("%.1f" % x for x in d))
    print("  weak transitions (under 0.8 x the local median) t:", weak)
    print("  their t mod 3:", "".join(str(t % 3) for t in weak), "| gaps:", [b - a for a, b in zip(weak, weak[1:])])

"""Colour against frame 0 of clips that have no start picture on disk (task 1448's face clips, read only).

Usage: python -I face1449.py CLIP...   (chroma magnitude and saturation over the frame minus a 16 px border)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sat1449 as s

FR = [0, 2, 4, 8, 24, 48, 120]
for clip in sys.argv[1:]:
    vid, w, h = s.load(clip)
    inner = np.zeros((h // 2, w // 2), bool)
    inner[s.M : -s.M, s.M : -s.M] = True
    rows = [s.stats(*s.planes(vid[f], w, h), inner) for f in FR if f < len(vid)]
    print(os.path.basename(clip))
    for k in ("chroma", "sat"):
        print(f"  {k:6s}/ frame 0:", " ".join(f"{r[k] / rows[0][k]:.3f}" for r in rows))
    print("  luma - frame 0 :", " ".join(f"{r['y'] - rows[0]['y']:+.2f}" for r in rows))

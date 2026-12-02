"""Cross-job check of the reference twins: same step noise fed, and how far the four speed defaults alone move each arm.

Usage: python -I xjob1125.py LABEL_A LABEL_B   (e.g. v1t.r v1t.rb); reads /home/smarton/fasth3/data/t1125/out/<label>/.
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t1125/out")


def pcc(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


a, b = sys.argv[1], sys.argv[2]
for ja in sorted((R / a).glob("*.json")):
    jb = R / b / ja.name.replace(a + "-", b + "-", 1)
    if not jb.exists():
        continue
    ra, rb = json.loads(ja.read_text()), json.loads(jb.read_text())
    la, lb = np.load(ja.with_suffix(".lat.npy")), np.load(jb.with_suffix(".lat.npy"))
    same_noise = ra.get("step_noise") == rb.get("step_noise")
    print(f"XJOB {ja.stem} vs {jb.stem}: final latent PCC {pcc(la, lb):.4f}; step noise fed {len(ra.get('step_noise') or [])} "
          f"and {len(rb.get('step_noise') or [])}, same hashes {same_noise}; start noise same {ra.get('noise_sha') == rb.get('noise_sha')} "
          f"({ra.get('noise_sha')}, {rb.get('noise_sha')})")

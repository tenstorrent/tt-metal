"""Task 1303: the same end-of-clip rows for task 1124's CPU reference clips made with the authors' code.

Reads the lossless PNG frames (base H3, official Diffusers pipeline on CPU; nothing of this tree in the path).
Luma here is PIL's 'L' of the RGB frame (full range), not the mp4's limited-range luma.
Usage: python -I ref_frames.py <out.jsonl> <label=frames folder> ...
"""
import json
import os
import sys

import numpy as np
from PIL import Image

out = sys.argv[1]
with open(out, "w") as f:
    for arg in sys.argv[2:]:
        label, folder = arg.split("=", 1)
        names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
        prev, steps = None, []
        for n in names:
            cur = np.asarray(Image.open(os.path.join(folder, n)).convert("L")).astype(np.int16)
            if prev is not None:
                steps.append(float(np.abs(cur - prev).mean()))
            prev = cur
        st = np.array(steps)
        med = float(np.median(st))
        k = (len(names) - 5) // 17
        zone = lambda j: float(st[17 * j : 17 * j + 4].mean() / st[17 * j - 13 : 17 * j - 1].mean())
        row = {"clip": folder, "label": label, "frames": len(names), "size": list(prev.shape[::-1]), "median": med,
               "last4": [float(x) for x in st[-4:]], "frozen": bool((st[-4:] < 0.1 * med).any()),
               "under_bar_elsewhere": int((st[:-4] < 0.1 * med).sum()), "end": zone(k),
               "inner": [zone(j) for j in range(1, k)], "steps": steps}
        f.write(json.dumps(row) + "\n")
        print(f"{label:<34} {len(names)} frames | " + " ".join(f"{x:6.3f}" for x in st[-4:]) + f" | {med:6.3f} | "
              + ("FROZEN" if row["frozen"] else "not frozen") + f" | low {row['under_bar_elsewhere']} | end {row['end']:.2f}"
              + f" | inside the clip median {np.median(row['inner']):.2f} min {min(row['inner']):.2f}", flush=True)

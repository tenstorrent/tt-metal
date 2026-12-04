"""Task 1303: end-of-clip rows for task 1124's base-H3 clips (mp4): the authors'-code CPU references beside this
tree's device twins from the same noise. Usage: python -I look2.py <frames folder> <clip.mp4> ..."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tail_frames import steps_of

for clip in sys.argv[2:]:
    r = steps_of(clip, os.path.join(sys.argv[1], os.path.basename(clip) + ".gray"))
    st = np.array(r["steps"])
    med = float(np.median(st))
    k = (r["frames"] - 5) // 17
    zone = lambda j: float(st[17 * j : 17 * j + 4].mean() / st[17 * j - 13 : 17 * j - 1].mean())
    inner = [zone(j) for j in range(1, k)]
    print(f"{os.path.basename(clip):<28} {r['w']}x{r['h']} {r['frames']} | " + " ".join(f"{x:6.3f}" for x in st[-4:])
          + f" | {med:6.3f} | " + ("FROZEN" if (st[-4:] < 0.1 * med).any() else "not frozen")
          + f" | end {zone(k):.2f} | inside {np.median(inner):.2f}", flush=True)

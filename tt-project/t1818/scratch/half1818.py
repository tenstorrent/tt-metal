"""Added read (no part of the rule): mean luma of the right half of the look frames, against frame 0."""
import sys
import numpy as np
from PIL import Image

carry, arm_a = sys.argv[1:3]
for arm, root in (("a", arm_a), ("e", carry + "/e"), ("w", carry + "/w")):
    for s in (42, 43, 44):
        out = []
        for f in (0, 24, 60, 120, 180):
            y = np.asarray(Image.open(f"{root}/s{s}/look-f{f:03d}.jpg").convert("L"), dtype=np.float32)
            h, w = y.shape
            out.append(f"f{f} whole {y[16:h-16, 16:w-16].mean():.0f} right half {y[16:h-16, w//2:w-16].mean():.0f}")
        print(arm, s, "; ".join(out))

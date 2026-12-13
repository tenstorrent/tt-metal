# frame1757.py: write the bottom half (frame-minus-the-one-before x8 panels, v1.3 left | v1.2 right) of a pair
# video at the named frames as PNG, and print the mean absolute value of each panel around grey over frames 24..last.
# Usage: frame1757.py <pair.mp4> <out prefix> <frame> [<frame> ...]
import sys

import av
import cv2
import numpy as np

path, prefix, want = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3:]}
acc = [0.0, 0.0]
n = 0
with av.open(path) as c:
    for i, fr in enumerate(c.decode(video=0)):
        a = fr.to_ndarray(format="rgb24")
        h, w = a.shape[:2]
        bot = a[h // 2 :]
        if i in want:
            cv2.imwrite(f"{prefix}-f{i:03d}.png", cv2.cvtColor(bot, cv2.COLOR_RGB2BGR))
        if i >= 24:
            g = bot[..., 1].astype(np.float32) - 128
            acc[0] += np.abs(g[40:, : w // 2]).mean()
            acc[1] += np.abs(g[40:, w // 2 :]).mean()
            n += 1
print(f"{path.split('/')[-1]}: frame-difference panel, mean |x8 diff| frames 24..{i}: v1.3 {acc[0]/n:.2f}  v1.2 {acc[1]/n:.2f}  ({w}x{h})")

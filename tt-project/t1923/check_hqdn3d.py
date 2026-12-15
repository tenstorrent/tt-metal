# Task 1923: the numpy rebuild of hqdn3d=0.0001:0.0001:6:4.5 (box/export1923.py) against ffmpeg, bit for bit, on
# the first N frames of a clip (project host, CPU).   check_hqdn3d.py <clip.mp4> <work dir> [N]
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "box"))
from export1923 import H, W, Hqdn3d

clip, work = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
os.makedirs(work, exist_ok=True)
FF = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
RAW = ["-f", "rawvideo", "-pix_fmt", "yuv420p"]
subprocess.run(FF + ["-i", clip, "-frames:v", str(n)] + RAW + [f"{work}/in.yuv"], check=True)
subprocess.run(FF + RAW + ["-s", f"{W}x{H}", "-i", f"{work}/in.yuv", "-vf", "hqdn3d=0.0001:0.0001:6:4.5"] + RAW + [f"{work}/ref.yuv"], check=True)
a = np.fromfile(f"{work}/in.yuv", np.uint8).reshape(-1, H * 3 // 2, W)
r = np.fromfile(f"{work}/ref.yuv", np.uint8).reshape(-1, H * 3 // 2, W)
dn = Hqdn3d()
worst = 0
diff = 0
for i in range(a.shape[0]):
    o = dn(a[i])
    d = np.abs(o.astype(np.int16) - r[i].astype(np.int16))
    worst = max(worst, int(d.max()))
    diff += int((d > 0).sum())
changed = int((a != r).sum())
print(f"HQDN3D frames {a.shape[0]} worst abs difference {worst} differing samples {diff} of {a.size}; the filter changed {changed} samples")
os.remove(f"{work}/in.yuv")
os.remove(f"{work}/ref.yuv")

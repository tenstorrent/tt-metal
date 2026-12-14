#!/usr/bin/env python3
"""task 1883: is RGB -> yuv420p of PyAV here the same as on the host that made the fp32 clip?
  swcheck1883.py FRAME.png CLIP-lossless.mp4 INDEX    (the PNG is frame INDEX of the clip's source)
Prints the count of differing bytes between the PNG converted here and the clip's frame (no codec loss, so exact)."""
import subprocess
import sys

import av
import numpy as np
from PIL import Image

png, clip, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
rgb = np.ascontiguousarray(np.asarray(Image.open(png).convert("RGB")))
here = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p").to_ndarray()
h, w = rgb.shape[:2]
raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-i", clip, "-vf", f"select=eq(n\\,{idx})",
                      "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
there = np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)
d = np.abs(here.astype(int) - there.astype(int))
print(f"swcheck frame {idx}: {int((d > 0).sum())} of {d.size} bytes differ, max {int(d.max())} (PyAV {av.__version__})")

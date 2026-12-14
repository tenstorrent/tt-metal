#!/usr/bin/env python3
"""task 1792: encode a folder of lossless frames (NNNN.png, the authors' decode) the way our export encodes a
device clip, so a flicker read of their clip and ours is on one encode.
  enc1792.py --frames DIR --out CLIP.mp4 --mode served|lossless|crf23 [--fps 24]
  enc1792.py --yuv FILE --size WxH --out CLIP.mp4 --mode served|lossless|crf23     (our device job's raw yuv420p frames)
served    libx264 preset ultrafast, crf 20, yuv420p, thread_type AUTO: the call of YuvVideoExport in
          models/tt_dit/utils/video.py (_x264_options) at tree 46dfa072d6a5, the tree that made our clips.
lossless  libx264 preset veryfast, qp 0, yuv420p (that file's LTX_EXPORT_LOSSLESS options): the frames with no codec
          loss beyond the 4:2:0 chroma.
crf23     libx264 at its defaults (preset medium, High profile) with crf 23: the encode of the authors' own export
          (diffusers encode_video) and of TT Console's clips, for a read beside a Console clip.
RGB to yuv420p is swscale's default (BT.601, limited range), as ffmpeg reads an untagged clip back. No sound track.
Run with python -I (PyAV, numpy, Pillow). No device, no model.
"""
import argparse
import glob
import os
import sys

import av
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--frames")
ap.add_argument("--yuv")
ap.add_argument("--size")
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=("served", "lossless", "crf23"), required=True)
ap.add_argument("--fps", type=int, default=24)
a = ap.parse_args()
if bool(a.frames) == bool(a.yuv) or (a.yuv and not a.size):
    sys.exit("give --frames DIR, or --yuv FILE with --size WxH")
if a.yuv:
    width, height = (int(v) for v in a.size.lower().split("x"))
    raw = np.memmap(a.yuv, dtype=np.uint8, mode="r")
    per = width * height * 3 // 2
    if raw.size % per:
        sys.exit(f"{a.yuv}: {raw.size} bytes is no whole number of {width}x{height} yuv420p frames")
    names = list(range(raw.size // per))
else:
    names = sorted(glob.glob(os.path.join(a.frames, "[0-9][0-9][0-9][0-9].png")))
    if not names:
        sys.exit(f"no NNNN.png frames in {a.frames}")
    width, height = Image.open(names[0]).size
options = {"served": {"preset": "ultrafast", "crf": "20"}, "lossless": {"preset": "veryfast", "qp": "0"},
           "crf23": {"crf": "23"}}[a.mode]
tmp = a.out + ".part.mp4"
container = av.open(tmp, mode="w")
stream = container.add_stream("libx264", rate=a.fps)
stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
stream.options = options
stream.thread_type = "AUTO"
for name in names:
    if a.yuv:
        planes = np.ascontiguousarray(raw[name * per : (name + 1) * per]).reshape(height * 3 // 2, width)
        frame = av.VideoFrame.from_ndarray(planes, format="yuv420p")
    else:
        rgb = np.asarray(Image.open(name).convert("RGB"))
        if rgb.shape[:2] != (height, width):
            sys.exit(f"{name} is {rgb.shape[1]}x{rgb.shape[0]}, not {width}x{height}")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(format="yuv420p")
    for packet in stream.encode(frame):
        container.mux(packet)
for packet in stream.encode():
    container.mux(packet)
container.close()
os.replace(tmp, a.out)
print(f"enc1792 {a.mode}: {len(names)} frames {width}x{height} from {a.frames or a.yuv} -> {a.out} "
      f"({os.path.getsize(a.out)} bytes, options {options}, PyAV {av.__version__})")

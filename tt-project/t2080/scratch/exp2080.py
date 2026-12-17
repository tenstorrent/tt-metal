"""t2080: raw yuv420 frames through the tree's default export (models/tt_dit/utils/video.py export_video_audio_yuv,
x264 ultrafast crf 20), no sound (the picture track does not depend on it).  Use: exp2080.py <clip.yuv> <out.mp4>"""
import os
import sys

import numpy as np

from models.tt_dit.utils import video

W, H = 1344, 768
for k in ("LTX_EXPORT_PRESET", "LTX_EXPORT_CRF", "LTX_EXPORT_LOSSLESS"):
    os.environ.pop(k, None)
frames = np.fromfile(sys.argv[1], dtype=np.uint8).reshape(-1, H * 3 // 2, W)
video.export_video_audio_yuv(frames, sys.argv[2], fps=24)

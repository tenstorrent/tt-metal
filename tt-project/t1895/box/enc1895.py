#!/usr/bin/env python3
"""enc1895.py TREE CLIP.yuv CLIP.audio.npy OUT.mp4: the delivered export of lossless frames, made again.

Calls the retained tree's own exporter (models/tt_dit/utils/video.py: export_video_audio_yuv, the function the
driver calls for every clip) on the frames and the sound a device job kept, with no LTX_EXPORT key set: libx264
preset ultrafast crf 20 yuv420p, AAC stereo. For task 1895's calibration (the same control bytes encoded three
times). CPU only: no model, no device. Run with the box venv's python -I.
"""
import importlib.util
import os
import sys

import numpy as np
import torch

W, H = 1344, 768
tree, yuv, wav, out = sys.argv[1:5]
for k in list(os.environ):
    assert not k.startswith("LTX_EXPORT"), f"{k} is set: not the delivered export"
spec = importlib.util.spec_from_file_location("video1895", os.path.join(tree, "models/tt_dit/utils/video.py"))
video = importlib.util.module_from_spec(spec)
sys.modules["video1895"] = video
spec.loader.exec_module(video)
frames = np.fromfile(yuv, np.uint8).reshape(-1, H * 3 // 2, W)
wave = torch.from_numpy(np.load(wav))
video.export_video_audio_yuv(frames, out, fps=24, audio=video.Audio(waveform=wave, sampling_rate=32000))
print(f"encoded {len(frames)} frames, x264 options {video._x264_options()}, sound {tuple(wave.shape)} at 32000 Hz -> {out}")

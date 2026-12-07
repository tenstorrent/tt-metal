"""Exports of task #1440's kept clips (CPU only): for each <name>.yuv (+ .aud.npy, .json) of the clips job,
<name>.uf20.mp4 with the tree's own export_video_audio_yuv at its defaults (x264 ultrafast crf 20, no filter:
the encode class of task #790's clips of 11-27) and <name>.raw17.mp4 (x264 veryfast crf 17, mbtree=0).

    python -I export1440.py <clips dir> <out dir>
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

VIDEO_PY = "/home/smarton/fasth3/data/t1440/tree-74d30a3909cd/models/tt_dit/utils/video.py"
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for key in ("LTX_EXPORT_PRESET", "LTX_EXPORT_CRF", "LTX_EXPORT_LOSSLESS"):
    assert key not in os.environ, key
spec = importlib.util.spec_from_file_location("video1440", VIDEO_PY)
V = importlib.util.module_from_spec(spec)
sys.modules["video1440"] = V
spec.loader.exec_module(V)
default = V._x264_options
assert default() == {"preset": "ultrafast", "crf": "20"}, default()
CLASSES = {"uf20": default, "raw17": lambda: {"preset": "veryfast", "crf": "17", "x264-params": "mbtree=0"}}
done = 0
for meta in sorted(src.glob("*-f*-s*.json")):
    name = meta.name[: -len(".json")]
    rec = json.loads(meta.read_text())
    shape = tuple(rec["raw"]["shape"])
    assert rec["raw"]["dtype"] == "uint8" and len(shape) == 3, rec["raw"]
    yuv = src / f"{name}.yuv"
    assert yuv.stat().st_size == int(np.prod(shape)), (name, yuv.stat().st_size, shape)
    frames = np.memmap(yuv, dtype=np.uint8, mode="r", shape=shape)
    wave = torch.from_numpy(np.load(src / f"{name}.aud.npy"))
    for tag, options in CLASSES.items():
        path = out / f"{name}.{tag}.mp4"
        if path.exists() and path.stat().st_size > 0:
            continue
        V._x264_options = options
        tmp = out / f"{name}.{tag}.tmp.mp4"
        V.export_video_audio_yuv(frames, str(tmp), fps=rec["fps"], audio=V.Audio(waveform=wave, sampling_rate=rec["sampling_rate"]))
        os.replace(tmp, path)
        done += 1
    print(f"EXPORT {name} frames {shape[0]} {shape[2]}x{shape[1] * 2 // 3}", flush=True)
print(f"EXPORT1440 done: {done} files written in {out}")

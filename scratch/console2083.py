"""File against file: the device job's clips through the tree's default export beside Console's seed 42 file.
console2083.py <out dir> <name=yuv or mp4> ...  A .yuv is exported first (export_video_audio_yuv, no sound), then
every file is decoded again and gets the rail | reel rows of proto2083.py's rows(). Not like for like against raw
frames."""
import json, sys
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t2080/scratch")
import phase17
from models.tt_dit.utils.video import export_video_audio_yuv

W, H = 1344, 768


def rows(y):
    out = {}
    for name, region in phase17.REGIONS.items():
        s = phase17.series(y, region)
        peaks = np.argsort(s)[::-1][:14]
        p = phase17.plain(y, region)
        x0, x1, y0, y1 = region
        r = y[:, y0:y1, x0:x1].astype(np.float32)
        d1 = np.abs(r[1:] - r[:-1]).mean(axis=(1, 2))  # index t: change from frame t to t + 1
        t = np.arange(d1.size)
        near = ((t % 17) >= 15) | ((t % 17) <= 1)  # the four changes around a mark: 15>16, 16>17, 17>18, 18>19
        near &= t >= 15
        out[name] = {
            "peaks17": int(sum(int(k) % 17 == 0 for k in peaks)),
            "lag17": round(phase17.lagcorr(s, 17), 3),
            "d2_mark": p["d2_17k"],
            "d2_else": p["d2_other"],
            "ratio": p["seam_ratio"],
            "d1_near": round(float(d1[near].mean()), 3),
            "d1_max_near": round(float(d1[near].max()), 3),
            "d1_else": round(float(d1[~near].mean()), 3),
        }
    return out


out = Path(sys.argv[1])
for arg in sys.argv[2:]:
    name, src = arg.split("=", 1)
    if src.endswith(".yuv"):
        yuv = np.fromfile(src, np.uint8).reshape(-1, H * 3 // 2, W)
        src = str(out / f"{name}.mp4")
        export_video_audio_yuv(yuv, src, fps=24, audio=None)
    with av.open(src) as box:
        stream = box.streams.video[0]
        y = np.stack([f.to_ndarray(format="yuv420p")[:H] for f in box.decode(stream)])
        facts = {"codec": stream.codec_context.name, "size": [stream.width, stream.height], "frames": len(y)}
    print("T2083 FILE", json.dumps({"name": name, "file": src, **facts, "rows": rows(y)}), flush=True)

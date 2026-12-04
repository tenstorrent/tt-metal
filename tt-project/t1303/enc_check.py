"""Task 1303: does the mp4 encode make the last frames still? Encodes existing lossless frames (one raw
yuv420p file a clip) with ffmpeg's libx264 under a few settings into the data folder, then reads the rule's
measures from each mp4 and the bytes the encoder gave the last two frames. No model runs here.
Usage: python -I enc_check.py <data folder> <out.jsonl> <label=file.yuv:WxH> ...
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tail_frames import steps_of  # noqa: E402

SETTINGS = {
    # models/tt_dit/utils/video.py:163-164 at origin/ltx-rt: the tree's default export
    "ultrafast-crf20": ["-preset", "ultrafast", "-crf", "20"],
    # the same function with LTX_EXPORT_PRESET=veryfast
    "veryfast-crf23": ["-preset", "veryfast", "-crf", "23"],
    # tt-project/t1253/measure1253.py:30 and t1302/measure1302.py:30: how the measured mp4 files were made
    "veryfast-crf17": ["-preset", "veryfast", "-crf", "17", "-x264-params",
                       "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"],
}


def packets(clip):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=pict_type,pkt_size", "-of", "csv=p=0", clip],
                         check=True, capture_output=True, text=True).stdout
    rows = [line.split(",") for line in out.split() if line]
    rows = [(int(a), b) if a.isdigit() else (int(b), a) for a, b in rows]
    mean = {t: float(np.mean([s for s, k in rows if k == t])) for t in {k for _, k in rows}}
    return [(k, s, round(s / mean[k], 3)) for s, k in rows[-2:]], {k: round(v) for k, v in mean.items()}


def main():
    data, out = sys.argv[1:3]
    os.makedirs(os.path.join(data, "enc"), exist_ok=True)
    for arg in sys.argv[3:]:
        label, rest = arg.split("=", 1)
        path, size = rest.rsplit(":", 1)
        for name, opts in SETTINGS.items():
            mp4 = os.path.join(data, "enc", f"{label}.{name}.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                            "-s", size, "-r", "24", "-i", path, "-an", "-c:v", "libx264", *opts,
                            "-pix_fmt", "yuv420p", "-r", "24", mp4], check=True)
            r = steps_of(mp4, mp4 + ".gray")
            st = np.array(r.pop("steps"))
            med = float(np.median(st))
            last = [float(x) for x in st[-4:]]
            tail, mean = packets(mp4)
            row = {"label": label, "setting": name, "frames": r["frames"], "median": med, "last4": last,
                   "frozen": bool(any(x < 0.1 * med for x in last)), "last2_packets": tail, "mean_bytes": mean,
                   "bytes": os.path.getsize(mp4)}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(label, name, "last4", " ".join(f"{x:.3f}" for x in last), "median", f"{med:.3f}",
                  "FROZEN" if row["frozen"] else "not", "last2", tail, "mean", mean, flush=True)
            os.remove(mp4)


if __name__ == "__main__":
    main()

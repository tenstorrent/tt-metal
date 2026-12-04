"""Task 1304: what x264's mbtree does to the last frames of an H3 clip in serving's encode.

Encodes existing lossless frames (one raw yuv420p file a clip, 24 fps) twice with serving's H3 x264 settings
as sulphur's note 91cf8c15d0dff950 states them: once as they are (mbtree on, x264's veryfast default) and once
with mbtree=0 added. Then decodes each mp4 and reads, against the lossless frames: the luma step of the last
4 frame pairs beside the clip's median step, the luma PSNR of single frames, the file size and the bytes of the
last two frames. No model runs here and no time is measured.
Usage: python -I enc_rows.py <data folder> <out.jsonl> <label=file.yuv:WxH> ...
"""
import json
import os
import subprocess
import sys

import numpy as np

SERVING = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0"
ARMS = {"mbtree-on": SERVING, "mbtree-off": SERVING + ":mbtree=0"}


def encode_cmd(path, size, params, mp4):
    # -threads 4 is ours (the CPU rule of blx04), not serving's; everything after -c:v is serving's.
    return ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", size, "-r", "24",
            "-i", path, "-an", "-threads", "4", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-x264-params", params, "-r", "24", mp4]


def luma_frames(stream, w, h):
    n = w * h * 3 // 2
    while True:
        buf = stream.read(n)
        if len(buf) < n:
            return
        yield np.frombuffer(buf, np.uint8, w * h).astype(np.int16)


def steps_of(frames):
    prev, steps = None, []
    for cur in frames:
        if prev is not None:
            steps.append(float(np.abs(cur - prev).mean()))
        prev = cur
    return steps


def packets(mp4):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=pict_type,pkt_size", "-of", "csv=p=0", mp4],
                         check=True, capture_output=True, text=True).stdout
    rows = [line.split(",") for line in out.split() if line]
    rows = [(int(a), b) if a.isdigit() else (int(b), a) for a, b in rows]
    mean = float(np.mean([s for s, k in rows if k == "P"]))
    return [(k, s, round(s / mean, 3)) for s, k in rows[-2:]], round(mean), "".join(sorted({k for _, k in rows}))


def main():
    data, out = sys.argv[1:3]
    os.makedirs(os.path.join(data, "enc"), exist_ok=True)
    for arg in sys.argv[3:]:
        label, rest = arg.split("=", 1)
        path, size = rest.rsplit(":", 1)
        w, h = (int(x) for x in size.split("x"))
        with open(path, "rb") as f:
            src_steps = steps_of(luma_frames(f, w, h))
        for arm, params in ARMS.items():
            mp4 = os.path.join(data, "enc", f"{label}.{arm}.mp4")
            cmd = encode_cmd(path, size, params, mp4)
            subprocess.run(cmd, check=True)
            dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                   stdout=subprocess.PIPE)
            prev, steps, psnr = None, [], []
            with open(path, "rb") as f:
                for cur, ref in zip(luma_frames(dec.stdout, w, h), luma_frames(f, w, h)):
                    if prev is not None:
                        steps.append(float(np.abs(cur - prev).mean()))
                    prev = cur
                    mse = float(((cur - ref).astype(np.float64) ** 2).mean())
                    psnr.append(float(10 * np.log10(255.0**2 / mse)) if mse else float("inf"))
            if dec.wait() != 0 or len(psnr) != len(src_steps) + 1:
                raise SystemExit(f"{mp4}: decoded {len(psnr)} frames, the lossless file has {len(src_steps) + 1}")
            tail, mean_p, types = packets(mp4)
            row = {"label": label, "arm": arm, "file": path, "mp4": mp4, "frames": len(psnr), "size": size,
                   "median": float(np.median(steps)), "last4": steps[-4:],
                   "src_median": float(np.median(src_steps)), "src_last4": src_steps[-4:],
                   "psnr_last": psnr[-1], "psnr_last2": psnr[-2], "psnr_120": psnr[120],
                   "psnr_mean": float(np.mean(psnr)), "psnr_min_before_tail": float(min(psnr[:-4])),
                   "bytes": os.path.getsize(mp4), "last2_packets": tail, "mean_p_bytes": mean_p, "frame_types": types,
                   "command": " ".join(cmd), "steps": steps, "psnr": psnr}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(label, arm, "last4", " ".join(f"{x:.3f}" for x in steps[-4:]), "median", f"{row['median']:.3f}",
                  "psnr last", f"{psnr[-1]:.2f}", "f120", f"{psnr[120]:.2f}", "bytes", row["bytes"], "last2", tail,
                  flush=True)


if __name__ == "__main__":
    main()

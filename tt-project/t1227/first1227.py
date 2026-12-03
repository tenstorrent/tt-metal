"""first1227.py <out.jsonl> <token> <clip.yuv> <first picture> <last picture>: frame 0 of a lossless 1344x768 yuv420p
clip against its first anchored picture, and the last frame against the last one, CPU only. A picture is converted by
ffmpeg to 1344x768 yuv420p (its default matrix), so the mean-luma difference carries that conversion: read it beside
the other arms' rows, not as an absolute. One JSON line: mean Y of picture and frame, and the PSNR of the Y planes."""
import json
import os
import subprocess
import sys

import numpy as np

W, H = (int(x) for x in os.environ.get("T1227_SIZE", "1344x768").split("x"))  # the clip's size
FRAME = W * H * 3 // 2


def picture_y(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", f"scale={W}:{H}", "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8)[: W * H].reshape(H, W).astype(np.float64)


def side(frame, picture):
    pic = picture_y(picture)
    mse = float(((frame - pic) ** 2).mean())
    return {"picture_y": round(float(pic.mean()), 2), "frame_y": round(float(frame.mean()), 2),
            "psnr_y": round(10 * np.log10(255.0**2 / mse), 2) if mse else None}


if __name__ == "__main__":
    out, token, clip, first, last = sys.argv[1:6]
    y = np.memmap(clip, dtype=np.uint8, mode="r").reshape(-1, H * 3 // 2, W)[:, :H]
    rec = {"token": token, "clip": clip, "first": side(y[0].astype(np.float64), first), "last": side(y[-1].astype(np.float64), last)}
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))

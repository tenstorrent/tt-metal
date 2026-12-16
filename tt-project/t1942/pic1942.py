# Task 1942 picture rows on the raw I420 frames of the job's clips (frames-<arm>-s<seed>.npy, [243, 1152, 1344] uint8, tv range):
#   pic1942.py <out root> <rows.jsonl> <arm:dir> ...     e.g. p83:plain/plain v1:voice/voice vs:voice/voice
# per clip: luma offset against the start picture at frames 0, 8, 24, 120 (grey levels, tv range, whole frame), PSNR of frame 0
# and of the last frame against the picture (the picture is both the start and the last picture), detail (mean |Y - 5x5 box|)
# at those frames as a ratio to the picture's, held-frame count, and still-pixel flicker (mean |frame - previous| on the
# stillest quarter of 32x32 blocks, frames 24..end, 2x2-averaged grey; task 1923's definition).
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

_s = importlib.util.spec_from_file_location("rows1886", "/home/smarton/fasth3/tt-metal/tt-project/t1886/rows1886.py")
r86 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(r86)
W, H = 1344, 768
PIC = "/home/smarton/fasth3/data/t1912/in/home.png"
FR = (0, 8, 24, 120)


def detail(y):
    y = y.astype(np.float32)
    return float(np.abs(y - uniform_filter(y, 5)).mean())


def flick(Y):
    g = Y[24:].astype(np.float32).reshape(-1, H // 2, 2, W // 2, 2).mean((2, 4))  # [t, 384, 672]
    d = np.abs(np.diff(g, axis=0))
    blk = d.reshape(d.shape[0], 12, 32, 21, 32).mean((0, 2, 4)).ravel()
    q = np.sort(blk)[: blk.size // 4]
    return round(float(q.mean()), 4)


def main(out, rows, specs):
    py, _ = r86.pic_y(PIC, W, H)
    py8 = py.astype(np.float32)
    pm, pd = float(py8.mean()), detail(py8)
    res = []
    for spec in specs:
        arm, d = spec.split(":")
        for s in (42, 43, 44):
            f = Path(out) / d / f"frames-{arm}-s{s}.npy"
            if not f.exists():
                continue
            a = np.load(f, mmap_mode="r")
            Y = a[:, :H, :]
            n = Y.shape[0]
            row = {"arm": arm, "seed": s, "frames": n, "pic_luma": round(pm, 2), "pic_detail": round(pd, 3)}
            for k in FR:
                y = np.asarray(Y[k]).astype(np.float32)
                row[f"luma_off_f{k}"] = round(float(y.mean()) - pm, 2)
                row[f"detail_ratio_f{k}"] = round(detail(y) / pd, 3)
            row["psnr_first"] = r86.psnr(np.asarray(Y[0]), np.clip(py8, 0, 255))
            row["psnr_last"] = r86.psnr(np.asarray(Y[n - 1]), np.clip(py8, 0, 255))
            row["luma_off_last"] = round(float(np.asarray(Y[n - 1]).mean()) - pm, 2)
            held = sum(int(np.array_equal(Y[i], Y[i - 1])) for i in range(1, n))
            row["held_frames"] = held
            row["flicker_still"] = flick(Y)
            res.append(row)
            print(json.dumps(row), flush=True)
    with open(rows, "a") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

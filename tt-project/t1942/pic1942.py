# Task 1942 picture rows of the job's clips, by the project's shared measures (no copy of them here):
#   pic1942.py <out root> <rows.jsonl> <twin arm>:<dir>~<arm>:<dir> ...     e.g. p32:plain/plain~vs:voice/voice
# per pair and seed, rows1886.measure_pair on the raw I420 frames (frames-<arm>-s<seed>.npy, [243, 1152, 1344] uint8,
# tv range, written out as a temporary .yuv for it): luma at frames 0, 8, 24, 120, frame 0 and the last frame against
# the picture (luma offset inside a 16 px border, PSNR against the rounded picture), and the arm against its twin.
# Per clip also measure1923.flick on its mp4 (still-pixel flicker: the stillest quarter of 32x32 blocks of the
# 672x384 full-range grey, frames 24..end), detail (mean |Y - 5x5 box|) at those frames as a ratio to the picture's,
# and the held-frame count. A clip named by two pairs gets one row.
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

TP = Path("/home/smarton/fasth3/tt-metal/tt-project")
PIC = "/home/smarton/fasth3/data/t1912/in/home.png"  # the start picture and the last picture


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r86 = _load("rows1886", TP / "t1886/rows1886.py")
m23 = _load("measure1923", TP / "t1923/measure1923.py")


def detail(y):
    y = np.asarray(y, dtype=np.float32)
    return float(np.abs(y - uniform_filter(y, 5)).mean())


def clip_row(arm, seed, d, side, pic_detail):
    y, _ = r86.frames_y(side["clip"])
    n = side["frames"]
    pic_luma = side["vs_first"]["picture_luma"]
    row = {"arm": arm, "seed": seed, "frames": n, "pic_luma": round(pic_luma, 2), "pic_detail": round(pic_detail, 3)}
    row["luma_off_f0"] = round(side["vs_first"]["luma_offset"], 2)
    for k in r86.LUMA_AT:
        if k:
            row[f"luma_off_f{k}"] = round(side["luma"][str(k)] - pic_luma, 2)
        row[f"detail_ratio_f{k}"] = round(detail(y[k]) / pic_detail, 3)
    row["psnr_first"] = side["vs_first"]["psnr_y"]
    row["psnr_last"] = side["vs_last"]["psnr_y"]
    row["luma_off_last"] = round(side["vs_last"]["luma_offset"], 2)
    row["held_frames"] = sum(int(np.array_equal(y[i], y[i - 1])) for i in range(1, n))
    row["flicker_still"] = round(m23.flick(str(d / f"clip-{arm}-s{seed}.mp4"))["still_quarter"], 4)
    return row


def main(out, rows, pairs):
    out, seen = Path(out), set()
    pic_detail = detail(r86.pic_y(PIC, r86.W, r86.H)[0])
    with open(rows, "a") as fh, tempfile.TemporaryDirectory(dir=out.parent / "tmp") as tmp:
        for pair in pairs:
            sides = [(arm, out / d) for arm, d in (s.split(":") for s in pair.split("~"))]
            for seed in (42, 43, 44):
                clips = []
                for arm, d in sides:
                    raw = Path(tmp) / f"{arm}-s{seed}.yuv"
                    np.load(d / f"frames-{arm}-s{seed}.npy", mmap_mode="r").tofile(raw)
                    clips.append({"yuv": str(raw), "first": PIC, "last": PIC})
                res = r86.measure_pair(f"{sides[1][0]}-s{seed}", *clips, {}, out)
                found = [{"pair": pair, "seed": seed, **res["after_vs_before"]}]
                for (arm, d), clip, side in zip(sides, clips, ("before", "after")):
                    if (arm, str(d), seed) not in seen:
                        seen.add((arm, str(d), seed))
                        found.append(clip_row(arm, seed, d, dict(res[side], clip=clip), pic_detail))
                    Path(clip["yuv"]).unlink()
                for row in found:
                    fh.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

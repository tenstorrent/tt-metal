"""Step 3 of task 1552: per-seed colour curves on the blocks that still show the start picture, on a finer frame grid.

Same measure as still1552.py (16x16 blocks, luma within 2 grey levels of its frame-0 distance to the picture), read at
more frames, for the shapes the gain-by-frame is meant for and for 8 s 1344x768 beside 15 s 1344x768.
Usage: curve1552.py CLIPS FRAMES OUT.json
"""

import json
import sys

import numpy as np

from still1552 import BLOCK, SLACK, blocks, frame_planes, picture_planes

SHAPES = [
    (15, 1344, 768),
    (8, 1344, 768),
    (15, 768, 768),
    (4, 768, 1344),
    (5, 768, 1344),
    (6, 768, 1344),
    (8, 768, 1344),
]


def frame_grid(count):
    points = set(range(0, 33, 2)) | set(range(40, 129, 8)) | set(range(144, count, 24)) | {count - 1}
    return sorted(k for k in points if k < count)


def main(clips, frames, out):
    rows = []
    for seconds, w, h in SHAPES:
        picture_y, picture_c = picture_planes(f"{frames}/ex4-first-{w}x{h}.png", w, h)
        reference = blocks(picture_c, BLOCK // 2)
        for seed in (42, 43, 44):
            arms = {
                arm: np.memmap(f"{clips}/v1t-ex4s-{seconds}-{w}x{h}-f8-{tag}-s{seed}.yuv", np.uint8, "r").reshape(
                    -1, h * 3 // 2, w
                )
                for arm, tag in (("on", "2p"), ("off", "2o"))
            }
            at = frame_grid(len(arms["off"]))
            row = {"seconds": seconds, "width": w, "height": h, "seed": seed, "at": at}
            row.update({key: [] for key in ("share", "on", "off", "whole_on", "whole_off")})
            first = None
            for k in at:
                apart = blocks(np.abs(frame_planes(arms["off"], k, w, h)[0] - picture_y), BLOCK) / BLOCK**2
                first = apart if first is None else first
                still = apart <= first + SLACK
                row["share"].append(round(float(still.mean()), 4))
                for arm, clip in arms.items():
                    chroma = blocks(frame_planes(clip, k, w, h)[1], BLOCK // 2)
                    row[arm].append(
                        round(float(chroma[still].sum() / reference[still].sum()), 4) if still.any() else None
                    )
                    row["whole_" + arm].append(round(float(chroma.sum() / reference.sum()), 4))
            rows.append(row)
            print(f"{seconds}-{w}x{h}-s{seed} frames={len(arms['off'])}", flush=True)
    with open(out, "w") as handle:
        json.dump(rows, handle)


if __name__ == "__main__":
    main(*sys.argv[1:4])

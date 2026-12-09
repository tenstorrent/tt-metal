"""Step 3 of task 1552, the cause read: the colour over time on one fixed set of blocks, those that still show the
start picture at frame AT (still1552.py's rule). A rise on a fixed set is a rise of the clip there; a level that is
there from frame 8 on is which blocks are left, not a rise. Usage: fixed1552.py CLIPS FRAMES SECONDS WxH AT"""

import sys

import numpy as np

from still1552 import BLOCK, SLACK, blocks, frame_planes, picture_planes


def main(clips, frames, seconds, size, at):
    w, h = map(int, size.split("x"))
    picture_y, picture_c = picture_planes(f"{frames}/ex4-first-{w}x{h}.png", w, h)
    reference = blocks(picture_c, BLOCK // 2)
    for seed in (42, 43, 44):
        arms = {
            arm: np.memmap(f"{clips}/v1t-ex4s-{seconds}-{w}x{h}-f8-{tag}-s{seed}.yuv", np.uint8, "r").reshape(
                -1, h * 3 // 2, w
            )
            for arm, tag in (("on", "2p"), ("off", "2o"))
        }
        count = len(arms["off"])
        apart = lambda k: blocks(np.abs(frame_planes(arms["off"], k, w, h)[0] - picture_y), BLOCK) / BLOCK**2
        first = apart(0)
        ends = [k for k in (int(at), count - 1) if k < count]
        keep = np.logical_and.reduce([apart(k) <= first + SLACK for k in ends])
        grid = sorted(set(range(0, 25, 4)) | set(range(32, count, 16)) | {count - 1})
        cells = []
        for k in grid:
            now = keep & (apart(k) <= first + SLACK)
            ratio = {
                arm: blocks(frame_planes(clip, k, w, h)[1], BLOCK // 2)[keep].sum() / reference[keep].sum()
                for arm, clip in arms.items()
            }
            cells.append(f"{k}:{ratio['off']:.3f}/{ratio['on']:.3f}/{now.sum() / max(keep.sum(), 1):.2f}")
        print(
            f"{seconds} s {w}x{h} s{seed}: {keep.mean():.3f} of the blocks still show the picture at {ends}; frame:off/on/part of the set still at that frame"
        )
        print("  " + " ".join(cells), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])

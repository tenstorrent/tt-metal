"""A second control beside task 1552's rows: the colour against the start picture on the blocks that still show it.

Line 1 reads the whole frame against the start picture, so it also reads the scene moving away from the picture.
Here, at each of line 1's frames, a 16x16 block counts only while its luma is still the picture's: its mean absolute
luma difference to the picture is at most 2 grey levels over what it was at frame 0 (the luma planes of the two arms
are byte-equal, so the set is the same for both). On those blocks: the sum of the chroma magnitude of the clip over
the picture's, trims on and trims off, and the share of the blocks that count. Usage: still1552.py DST CLIPS FRAMES OUT
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BLOCK, SLACK = 16, 2.0


def still_block_sums(plane, size):
    rows, columns = plane.shape[0] // size, plane.shape[1] // size
    return plane[: rows * size, : columns * size].reshape(rows, size, columns, size).sum(axis=(1, 3), dtype=np.float64)


def picture_planes(path, w, h):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    assert rgb.shape[:2] == (h, w), f"{path} is not {w}x{h}"
    y = 16 + np.rint(rgb @ np.float32((65.481, 128.553, 24.966)) / 255)
    half = rgb.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    u, v = (np.rint(half @ np.float32(row) / 255) for row in ((-37.797, -74.203, 112.0), (112.0, -93.786, -18.214)))
    return y, np.hypot(u, v)


def frame_planes(clip, k, w, h):
    frame = clip[k]
    quarter = h // 4
    u = frame[h : h + quarter].reshape(h // 2, -1).astype(np.float32) - 128
    v = frame[h + quarter :].reshape(h // 2, -1).astype(np.float32) - 128
    return frame[:h].astype(np.float32), np.hypot(u, v)


def main(dst, clips, frames, out):
    lines = []
    for path in sorted(Path(dst).glob("ex4s-*.json")):
        row = json.loads(path.read_text())
        name, w, h, at = row["name"], row["width"], row["height"], row["at"]
        stem = name.rsplit("-s", 1)
        size = w * h * 3 // 2
        arms = {
            arm: np.memmap(f"{clips}/v1t-{stem[0]}-f8-{tag}-s{stem[1]}.yuv", np.uint8, "r").reshape(-1, h * 3 // 2, w)
            for arm, tag in (("on", "2p"), ("off", "2o"))
        }
        assert arms["on"].size == arms["off"].size and arms["on"].size % size == 0, name
        picture_y, picture_c = picture_planes(f"{frames}/ex4-first-{w}x{h}.png", w, h)
        reference = still_block_sums(picture_c, BLOCK // 2)
        first = None
        shares, ratios = [], {"on": [], "off": []}
        for k in at:
            y, _ = frame_planes(arms["off"], k, w, h)
            apart = still_block_sums(np.abs(y - picture_y), BLOCK) / BLOCK**2
            first = apart if first is None else first
            still = apart <= first + SLACK
            shares.append(still.mean())
            for arm, clip in arms.items():
                chroma = still_block_sums(frame_planes(clip, k, w, h)[1], BLOCK // 2)
                ratios[arm].append(chroma[still].sum() / reference[still].sum() if still.any() else float("nan"))
        lines.append(
            f"{name} F={'/'.join(map(str, at))} share={'/'.join(f'{s:.2f}' for s in shares)}"
            f" off={'/'.join(f'{r:.4f}' for r in ratios['off'])} on={'/'.join(f'{r:.4f}' for r in ratios['on'])}"
        )
        print(lines[-1], flush=True)
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:5])

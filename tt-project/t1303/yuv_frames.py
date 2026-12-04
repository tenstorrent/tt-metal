"""Task 1303: the rule's measures from lossless frames kept as one raw yuv420p file a clip.

Reads the luma plane of each frame straight from the file (no decode), so no video encoder is in
the way. Same measures as tail_frames.py. Rule: 'frozen' = a luma step between two of the last
frames under a tenth of the clip's median step.
Usage: python -I yuv_frames.py <out.jsonl> <label=file.yuv:WxH> ...
"""
import json
import os
import sys

import numpy as np

LAST = 4


def steps_of(path, w, h):
    frame = w * h * 3 // 2
    n = os.path.getsize(path) // frame
    assert n * frame == os.path.getsize(path), (path, w, h)
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, frame))
    steps, same, peak = [], [], []
    prev = mm[0, : w * h].astype(np.int16)
    for i in range(1, n):
        cur = mm[i, : w * h].astype(np.int16)
        d = np.abs(cur - prev)
        steps.append(float(d.mean()))
        same.append(float((d == 0).mean()))
        peak.append(int(d.max()))
        prev = cur
    return n, steps, same, peak


def main():
    out = sys.argv[1]
    for arg in sys.argv[2:]:
        label, rest = arg.split("=", 1)
        path, size = rest.rsplit(":", 1)
        w, h = map(int, size.split("x"))
        n, steps, same, peak = steps_of(path, w, h)
        st = np.array(steps)
        med = float(np.median(st))
        last = [float(x) for x in st[-LAST:]]
        row = {"label": label, "file": path, "w": w, "h": h, "frames": n, "median": med, "last4": last,
               "last12": [float(x) for x in st[-12:]],
               "frozen": bool(any(x < 0.1 * med for x in last)),
               "under_bar_elsewhere": int((st[:-LAST] < 0.1 * med).sum()),
               # share of luma pixels that do not change at all, and the largest change, in the last 4 pairs
               "same_share_last4": same[-LAST:], "peak_last4": peak[-LAST:],
               "same_share_median": float(np.median(same)), "steps": steps}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(label, n, "last4", " ".join(f"{x:.3f}" for x in last), "median", f"{med:.3f}",
              "FROZEN" if row["frozen"] else "not", "last12", " ".join(f"{x:.2f}" for x in st[-12:]),
              "same", " ".join(f"{x:.2f}" for x in same[-LAST:]), "peak", peak[-LAST:], flush=True)


if __name__ == "__main__":
    main()

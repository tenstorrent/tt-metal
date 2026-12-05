#!/usr/bin/env python3
"""Task 1332: the head row of RULE-DIP.txt (down-shift D over frames 1-8) on task 1315's old Eros exports. CPU only.

  head1332.py OUT.jsonl CLIP.mp4...

One line a clip: dy at frames 1..8, D (largest dy over frames 1..8, 0 when no frame is lower than frame 0), sink
(frames 1..6) and pulse, with measure1260's shift on the head window (240, 328, 224, 208), as measure1317.shifts does.
Only the first 13 frames of a clip are decoded. Run through harness/bin/fasth3-cpu with python -I.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1260"))
import measure1260 as m  # noqa: E402  the shift of the head-dip rule

W, H = 1344, 768
HEAD = (240, 328, 224, 208)  # RULE-DIP.txt part 1


def first_frames(path, n=13):
    """Luma (0..255 float, from the stored TV-range Y) of the first n frames."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(path), "-frames:v", str(n), "-f",
                          "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)
    assert len(a) == n, (path, len(a))
    return m.luma(np.ascontiguousarray(a[:, :H]))


def row(path):
    y = first_frames(path)
    m.HEAD = HEAD
    a0 = m.win(y[0], HEAD)
    sh = {0: (0, 0)}
    for t in range(1, 13):
        sh[t] = m.shift(a0, y[t])
    mv = {t: math.hypot(*sh[t]) for t in sh}
    return {"name": Path(path).stem, "dy_1_8": [sh[t][1] for t in range(1, 9)], "dx_1_8": [sh[t][0] for t in range(1, 9)],
            "D": max(0, max(sh[t][1] for t in range(1, 9))), "sink": max(0, max(sh[t][1] for t in range(1, 7))),
            "pulse": round(max(mv[t] for t in range(1, 7)) - min(mv[t] for t in range(7, 13)), 3)}


def main():
    out, clips = Path(sys.argv[1]), sys.argv[2:]
    done = {json.loads(line)["name"] for line in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a") as f:
        for c in clips:
            if Path(c).stem in done:
                continue
            r = row(c)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["name"], "D", r["D"], "dy", r["dy_1_8"], flush=True)


if __name__ == "__main__":
    main()

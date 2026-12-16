#!/usr/bin/env python3
"""Task 1973 (rows only): does the mouth keep moving outside the user's line?

Per clip and frame: the mean frame-to-frame change of the mouth box and of the forehead box (head motion alone moves
both), and the share of dark pixels in the mouth box (an open mouth). The pictures are the same in every clip (not
offset), so the boxes are fixed: full-size pixels x0, y0, x1, y1.

  python -I mouth1973.py VIDDIR OUT.jsonl      (PyAV; one clip-*.mp4 per row, tag = hv-<name after clip->)
"""
import json, sys
from pathlib import Path

import av
import numpy as np

MOUTH = (600, 275, 735, 365)
BROW = (600, 110, 735, 190)
DARK = 70


def main():
    vid, outp = Path(sys.argv[1]), Path(sys.argv[2])
    with outp.open("w") as f:
        for p in sorted(vid.glob("clip-*.mp4")):
            c = av.open(str(p))
            s = c.streams.video[0]
            fps = float(s.average_rate)
            prev, dm, db, op = None, [], [], []
            for fr in c.decode(s):
                g = fr.to_ndarray(format="gray").astype(np.float32)
                m = g[MOUTH[1]:MOUTH[3], MOUTH[0]:MOUTH[2]]
                b = g[BROW[1]:BROW[3], BROW[0]:BROW[2]]
                op.append(round(float((m < DARK).mean()), 4))
                if prev is not None:
                    dm.append(round(float(np.abs(m - prev[0]).mean()), 3))
                    db.append(round(float(np.abs(b - prev[1]).mean()), 3))
                prev = (m, b)
            c.close()
            f.write(json.dumps({"tag": "hv-" + p.stem[5:], "fps": fps, "frames": len(op), "d_mouth": dm, "d_brow": db,
                                "open": op}) + "\n")
            print("MOUTH", p.stem, len(op), fps, flush=True)
    print("mouth1973-done", flush=True)


if __name__ == "__main__":
    main()

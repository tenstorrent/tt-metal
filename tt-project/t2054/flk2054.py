#!/usr/bin/env python3
"""t2054: still-pixel flicker of a same-noise pair on one common still mask.

h3_clip_measures.still_flicker reads each clip on its own still mask (|frame 24 - frame 8| < 3 in a 5x5 mean), so
two arms whose motion differs are read on different pixels. This prints, a pair: each arm on its own mask (the
table's figure), on the pixels still in both arms, and on the other arm's mask, with each mask's share of the frame.

usage: flk2054.py PAIRS.tsv   (left.mp4 <tab> right.mp4 <tab> tag ...), one JSON line a pair
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pic2054  # noqa: E402


def flick(np, y, mask):
    return round(float(np.mean([np.abs(y[i + 1] - y[i])[mask].mean() for i in range(24, len(y) - 1, 4)])), 4)


def main():
    import numpy as np

    m = pic2054.load_h3()
    for line in Path(sys.argv[1]).read_text().splitlines():
        f = line.split("\t")
        if len(f) < 3 or f[0].startswith("#"):
            continue
        ys = []
        for clip in f[:2]:
            w, h, _ = m.probe(clip)
            ys.append(m.trim(m.read_luma(clip, None, (w, h)), 16, None)[0])
        ma, mb = (m.still_mask(y) for y in ys)
        both = ma & mb
        print(
            json.dumps(
                {
                    "tag": f[2],
                    "share": {
                        "left": round(float(ma.mean()), 4),
                        "right": round(float(mb.mean()), 4),
                        "both": round(float(both.mean()), 4),
                    },
                    "own": [flick(np, ys[0], ma), flick(np, ys[1], mb)],
                    "common": [flick(np, ys[0], both), flick(np, ys[1], both)],
                    "on_left_mask": [flick(np, ys[0], ma), flick(np, ys[1], ma)],
                    "on_right_mask": [flick(np, ys[0], mb), flick(np, ys[1], mb)],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

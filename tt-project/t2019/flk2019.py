#!/usr/bin/env python3
"""t2019 (flk1971.py, the measure unchanged): still-pixel flicker of a same-noise pair on one common still mask.

h3_clip_measures.still_flicker reads each clip on its own still mask (|frame 24 - frame 8| < 3 in a 5x5 mean), so
two arms whose motion differs are read on different pixels. This prints, a pair: each arm on its own mask (the
table's figure), on the pixels still in both arms, and on the other arm's mask, with each mask's share of the frame.

usage: flk2019.py PAIRS.tsv [MASK_DIR]   (left.mp4 <tab> right.mp4 <tab> tag ...), one JSON line a pair
t2019 only: with MASK_DIR the common mask of each pair is saved as MASK_DIR/<tag>-still.png (white = still in both
arms, full frame size, the 16 px border black) for the look video's frame-difference pane.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pic2019 as pic1971  # noqa: E402


def flick(np, y, mask):
    return round(float(np.mean([np.abs(y[i + 1] - y[i])[mask].mean() for i in range(24, len(y) - 1, 4)])), 4)


def main():
    import numpy as np

    m = pic1971.load_h3()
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
        if len(sys.argv) > 2:
            from PIL import Image

            Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.pad(both, 16).astype(np.uint8) * 255).save(Path(sys.argv[2]) / (f[2] + "-still.png"))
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

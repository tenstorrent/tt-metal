#!/usr/bin/env python3
"""partc1125.py PICTURE CLIP...: RULE.txt part (c)'s numbers of a still-camera clip, one line a clip (task #1125).

The model accuracy method's own code (tt-project/t1124/method1124.py, unchanged): mean change a frame on first.py's
two static windows (sign text 1150,300,192 and leaves 0,270,192, frames 24 to the last), sharpness of frames 0, 8, 24
and 120 as a share of the start picture's own (the picture through the clip's codec), and the luma fit of frames
0, 8, 24 and 120 against the start picture. Numbers only: the crops are read first (cropc1125.py), and nobody
watched motion.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t1124"))
import method1124 as M  # noqa: E402

picture = sys.argv[1]
for clip in sys.argv[2:]:
    m = M.method(clip, picture=picture, still_camera=True)
    w, h = M.size(clip)
    g = M.read(clip, w, h, "gray")
    last = min(120, len(g) - 1)
    share = m["sharpness_f0_24_share_of_picture"]
    sharp = {0: share[0], 8: share[8], 24: share[24], last: round(M.lap(g[last]) / m["picture_sharpness"], 3)}
    fit = m["luma_fit_against_picture"]
    row = {"clip": Path(clip).name, "frames": m["frames"], "static_text": m["static_text"], "static_leaves": m["static_leaves"],
           "sharpness_share_of_picture": {f"f{k}": v for k, v in sharp.items()}, "luma_fit": fit,
           "mean_luma_f0_f24_f120": [m["mean_luma"][0], m["mean_luma"][24], m["mean_luma"][last]]}
    print("ROW " + json.dumps(row))
    print(f"{Path(clip).name:34s} static text {m['static_text']:.2f} leaves {m['static_leaves']:.2f} | sharp "
          + " ".join(f"f{k} {v:.2f}" for k, v in sharp.items()) + " | luma vs picture: "
          + "; ".join(f"{k} {v['gain']:.3f} x {v['offset']:+.1f} (shadows {v['shadows']}, highlights {v['highlights']})" for k, v in fit.items())
          + f" | mean luma f0 {m['mean_luma'][0]:.1f} f24 {m['mean_luma'][24] - m['mean_luma'][0]:+.1f} f{last} {m['mean_luma'][last] - m['mean_luma'][0]:+.1f}")

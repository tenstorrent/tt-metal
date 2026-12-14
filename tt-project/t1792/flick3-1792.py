#!/usr/bin/env python3
"""task 1792: still-area flicker of several clips of one scene, in grey levels, on the same blocks.
  flick3-1792.py --clip NAME=CLIP.mp4 [--clip NAME=CLIP.mp4 ...] --label TEXT --out FILE.json
The first clip is the reference. Decode and measure are clipcmp1792.py's: ffmpeg rgb24, luma = BT.709 weights on
8-bit RGB, flicker = mean |frame n+1 - frame n| of luma over frames 24 to last on the 20 % of 16x16 blocks that move
least (block mean of the per-pixel temporal std; the outer block is left out). Three picks of the blocks:
  ref  stillest in the first clip (the pick of clipcmp1792.py's headline ratio)
  all  stillest by the largest motion over all the clips given (no pick in one clip's favour)
  own  each clip's own stillest blocks (what a clip shows alone; the only pick that fits a clip of other content)
A line a clip: grey levels a pick, its ratio to the first clip, and the motion of the picked blocks in that clip.
Run with python -I (numpy, Pillow for the import). No model, no device, no scoring.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's folder out
import numpy as np  # noqa: E402

import clipcmp1792 as cc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--clip", action="append", required=True, help="NAME=PATH; the first is the reference")
ap.add_argument("--label", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
clips = [c.split("=", 1) for c in a.clip]
data, size = {}, None
for name, path in clips:
    frames, info = cc.decode(path, size)
    size = size or (info["width"], info["height"])
    y = cc.luma(frames)
    del frames
    lo = cc.FLICK_FROM if len(y) >= cc.FLICK_FROM + 9 else 0
    motion, steps = cc.motion_steps(y[lo:])
    data[name] = dict(path=path, frames=len(y), lo=lo, motion=motion, steps=steps,
                      encode="%s %s %s" % (info.get("pix_fmt"), *cc.tags(info)))
    del y
n = min(d["frames"] for d in data.values())
ref = clips[0][0]
picks = {"ref": cc.lowest(data[ref]["motion"]),
         "all": cc.lowest(np.maximum.reduce([d["motion"] for d in data.values()]))}
rows = {}
for name, d in data.items():
    steps = d["steps"][: n - 1 - d["lo"]]
    row = {}
    for pick, mask in list(picks.items()) + [("own", cc.lowest(d["motion"]))]:
        row[pick] = dict(grey=float(steps[:, mask].mean()), motion=float(d["motion"][mask].mean()))
    rows[name] = row
for name, row in rows.items():
    for pick in row:
        base = rows[ref][pick]["grey"]
        row[pick]["ratio"] = row[pick]["grey"] / base if base > 0 else None
res = dict(label=a.label, decoder=cc.DECODER, block=cc.BLOCK, share=cc.STILL_SHARE, frames=[data[ref]["lo"], n - 1],
           blocks=int(picks["ref"].sum()), reference=ref,
           clips={name: dict(path=data[name]["path"], frames=data[name]["frames"], encode=data[name]["encode"], **rows[name])
                  for name in rows})
with open(a.out + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
os.replace(a.out + ".tmp", a.out)
print(f"flick3 {a.label}: still-area flicker in grey levels, frames {data[ref]['lo']}-{n - 1}, the {cc.STILL_SHARE:.0%} "
      f"of {cc.BLOCK}x{cc.BLOCK} blocks that move least ({res['blocks']} blocks); ratio = to {ref}; {cc.DECODER}")
print(f"{'clip':<26}{'pick ref':>10}{'ratio':>8}{'pick all':>10}{'ratio':>8}{'pick own':>10}{'ratio':>8}   motion of the picked blocks (ref/all/own)")
for name, row in rows.items():
    cells = "".join(f"{row[p]['grey']:>10.3f}{row[p]['ratio']:>8.2f}" for p in ("ref", "all", "own"))
    print(f"{name:<26}{cells}   {row['ref']['motion']:.2f}/{row['all']['motion']:.2f}/{row['own']['motion']:.2f}")

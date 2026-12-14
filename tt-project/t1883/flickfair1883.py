#!/usr/bin/env python3
"""task 1883: still-area flicker of clips that are different pictures of one prompt, on fair block sets.
  flickfair1883.py --clip NAME=CLIP.mp4 [--clip NAME=CLIP.mp4 ...] [--other NAME=CLIP.mp4] --label TEXT --out FILE.json
The first clip is the reference. Decode and measure are clipcmp1792.py's: ffmpeg rgb24, luma = BT.709 weights on
8-bit RGB, flicker = mean |frame n+1 - frame n| of luma over frames 24 to last, on 16x16 blocks (outer ring left
out), a block's motion = block mean of the per-pixel temporal std. Block sets (each 20 % of the blocks but `strict`):
  ref     stillest in the reference: NOT comparable between different pictures, kept to show what it does
  turned  stillest in the clip of the row (the same pair with the pick turned round)
  both    lowest by the larger of the reference's and the clip's motion: blocks still in both of the pair
  strict  blocks that are in the reference's own stillest 20 % and in the clip's own stillest 20 % (count given)
  all     lowest by the largest motion over all --clip clips
  own     each clip's own stillest blocks
A row a clip: on each set the reference's grey levels, the clip's, and clip / reference (own: each on its own set).
--other: a clip of other content (Console): its own set only, on the same frame window.
Run with python -I (numpy, Pillow for the import). No model, no device, no scoring.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1792"))
import numpy as np  # noqa: E402

import clipcmp1792 as cc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--clip", action="append", required=True, help="NAME=PATH; the first is the reference")
ap.add_argument("--other", action="append", default=[], help="NAME=PATH; other content, own blocks only")
ap.add_argument("--label", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
clips = [c.split("=", 1) for c in a.clip]
others = [c.split("=", 1) for c in a.other]
data, size, n = {}, None, None
for name, path in clips + others:
    frames, info = cc.decode(path, size if [name, path] in clips else None)
    if [name, path] in clips:
        size = size or (info["width"], info["height"])
        n = len(frames) if n is None else min(n, len(frames))
    y = cc.luma(frames[:n] if n else frames)
    total = len(frames)
    del frames
    lo = cc.FLICK_FROM if len(y) >= cc.FLICK_FROM + 9 else 0
    motion, steps = cc.motion_steps(y[lo:])
    data[name] = dict(path=path, frames=total, lo=lo, motion=motion, steps=steps,
                      encode="%s %s %s" % (info.get("pix_fmt"), *cc.tags(info)), size=(info["width"], info["height"]))
    del y
ref = clips[0][0]
lo = data[ref]["lo"]


def grey(name, mask):
    return float(data[name]["steps"][: n - 1 - lo][:, mask].mean())


def cell(name, mask, base=ref, base_mask=None):
    r, c = grey(base, mask if base_mask is None else base_mask), grey(name, mask)
    return dict(ref=r, clip=c, ratio=c / r if r > 0 else None, blocks=int(mask.sum()),
                motion_ref=float(data[base]["motion"][mask if base_mask is None else base_mask].mean()),
                motion_clip=float(data[name]["motion"][mask].mean()))


own = {name: cc.lowest(data[name]["motion"]) for name in data}
m_all = cc.lowest(np.maximum.reduce([data[name]["motion"] for name, _ in clips]))
rows = {}
for name, _ in clips:
    strict = own[ref] & own[name]
    rows[name] = dict(ref=cell(name, own[ref]), turned=cell(name, own[name]),
                      both=cell(name, cc.lowest(np.maximum(data[ref]["motion"], data[name]["motion"]))),
                      strict=cell(name, strict) if strict.any() else None,
                      all=cell(name, m_all), own=cell(name, own[name], base_mask=own[ref]))
matrix = {name: {pick: grey(name, own[pick]) for pick, _ in clips} for name, _ in clips}
other_rows = {}
for name, _ in others:
    d = data[name]
    g = float(d["steps"][: n - 1 - d["lo"]][:, own[name]].mean())
    other_rows[name] = dict(own=g, ratio_to_ref_own=g / rows[ref]["own"]["ref"], blocks=int(own[name].sum()),
                            frames=d["frames"], size=d["size"], encode=d["encode"], path=d["path"])
res = dict(label=a.label, decoder=cc.DECODER, block=cc.BLOCK, share=cc.STILL_SHARE, frames=[lo, n - 1],
           blocks=int(own[ref].sum()), reference=ref, matrix=matrix, others=other_rows,
           clips={name: dict(path=data[name]["path"], frames=data[name]["frames"], encode=data[name]["encode"],
                             **rows[name]) for name in rows})
with open(a.out + ".tmp", "w") as f:
    json.dump(res, f, indent=1)
os.replace(a.out + ".tmp", a.out)
print(f"flickfair {a.label}: still-area flicker in grey levels of 255, frames {lo}-{n - 1}, {cc.BLOCK}x{cc.BLOCK} blocks, "
      f"a set = the {cc.STILL_SHARE:.0%} that move least ({res['blocks']} blocks); reference = {ref}; {cc.DECODER}")
print("a cell: reference / clip (clip : reference) on the same blocks; own: each on its own stillest blocks")
head = f"{'clip':<10}" + "".join(f"{h:>26}" for h in ("still in both", "strict both [blocks]", "still in all", "own stillest",
                                                       "ref's stillest (not comp.)", "the clip's stillest"))
print(head)
for name, row in rows.items():
    out = f"{name:<10}"
    for pick in ("both", "strict", "all", "own", "ref", "turned"):
        c = row[pick]
        if c is None:
            out += f"{'no blocks':>26}"
            continue
        text = f"{c['ref']:.3f} / {c['clip']:.3f} ({c['ratio']:.2f})"
        if pick == "strict":
            text += f" [{c['blocks']}]"
        out += f"{text:>26}"
    print(out)
print("matrix, grey levels: row = clip measured, column = whose stillest blocks")
print(f"{'':<10}" + "".join(f"{pick:>10}" for pick, _ in clips))
for name, _ in clips:
    print(f"{name:<10}" + "".join(f"{matrix[name][pick]:>10.3f}" for pick, _ in clips))
for name, r in other_rows.items():
    print(f"{name} (other content, {r['frames']} frames {r['size'][0]}x{r['size'][1]}, {r['encode']}): own stillest "
          f"{r['own']:.3f}, {r['ratio_to_ref_own']:.2f} x {ref}'s own")

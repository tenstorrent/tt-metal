#!/usr/bin/env python3
"""Cell fast-landing, CPU only: the landed arithmetic (one plain mean per channel over latent frames 1 on, added to
those frames) beside task 1449's (least-squares fit of a constant, `(done + back) - done` on every frame), on the
saved latents of the measured pairs: `up` is the clip before the refine pass, the 2e `lat` after it without the
correction, the ec `lat` with 1449's. Prints one JSON line per pair.

usage: meanfit1482.py <dir> <stem with {arm}> ...   e.g. v1th-ex4fl-10-f3r1-{arm}-s44
"""
import json, sys
import numpy as np
import torch

d = sys.argv[1]
FRAMES = (72,)  # 10 s at 1344x768: 72576 rows, 42 x 24 a latent frame
for stem in sys.argv[2:]:
    load = lambda arm, kind: torch.from_numpy(np.load(f"{d}/{stem.format(arm=arm)}.{kind}.npy")).double()
    up, lat2e, latec = load("2e", "up"), load("2e", "lat"), load("ec", "lat")
    out = {"stem": stem, "shapes": [list(up.shape), list(lat2e.shape), list(latec.shape)]}
    # Rows as the pipeline holds them: keyframe rows first, then the clip's, frame-major, one row per latent pixel.
    key, channels = len(lat2e) - len(up), up.shape[-1]
    for frames in FRAMES:
        color = lambda rows: rows.reshape(frames, -1, channels).mean(1)  # (frames, channels)
        before, after = color(up), color(lat2e[key:])
        back = (before - before[:1]) - (after - after[:1])
        mean = back[1:].mean(0)
        ones = torch.ones(frames - 1, 1, dtype=back.dtype)
        fit = (ones @ torch.linalg.lstsq(ones, back[1:]).solution)[0]
        later = key + len(up) // frames
        mine, theirs = lat2e.clone(), lat2e.clone()
        mine[later:] += mean
        theirs[later:] += fit
        out[f"frames={frames}"] = {
            "amount_abs_max": float(mean.abs().max()),
            "mean_minus_fit_abs_max": float((mean - fit).abs().max()),
            "ec_minus_2e_abs_max": float((latec - lat2e).abs().max()),
            "ec_minus_2e_first_frame_and_keyframes_abs_max": float((latec - lat2e)[:later].abs().max()),
            "ec_minus_mine_abs_max": float((latec - mine).abs().max()),
            "ec_minus_theirs_abs_max": float((latec - theirs).abs().max()),
        }
    print(json.dumps(out))

# The same in float32, as the pipeline runs it: the landed lines beside task 1449's (`follow_first_frame` with degree 0
# and `keep_frame_color`), on the last pair's rows. `up` stands in for the rows before the re-noise.
up32, rows = up.float(), lat2e.float()
frames = FRAMES[0]
color = lambda r: r.reshape(frames, -1, channels, r.shape[-1] // channels).mean((1, 3))
before, after = color(up32), color(rows[key:])
back = ((before - before[:1]) - (after - after[:1]))[1:].mean(0)
later = key + len(up32) // frames
mine = rows.clone()
mine[later:] = (mine[later:].unflatten(-1, (channels, -1)) + back[:, None]).flatten(-2)
kept = (before - before[:1]) - (after - after[:1])
ones = torch.ones(frames - 1, 1)
kept[1:] = ones @ torch.linalg.lstsq(ones, kept[1:]).solution
moved = (after + kept) - color(rows[key:])
theirs = rows.clone()
theirs[key:] = (rows[key:].reshape(frames, -1, channels, 1) + moved[:, None, :, None]).reshape(rows[key:].shape)
diff = (mine - theirs).abs()
print(
    json.dumps(
        {
            "float32": {
                "entries": diff.numel(),
                "differ": int((diff > 0).sum()),
                "abs_max": float(diff.max()),
                "amount_abs_max": float(back.abs().max()),
                "first_frame_and_keyframes_equal_2e": bool(
                    (mine[:later] == rows[:later]).all() and (theirs[:later] == rows[:later]).all()
                ),
            }
        }
    )
)

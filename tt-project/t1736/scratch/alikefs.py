#!/usr/bin/env python3
"""Task 1736, coordinator update of 00:55 PST 12-13: do the first-forward-dense arm's seed-44 text misses (flicker, swim)
stay when the still area is read only on the frames where both clips move alike?  alikefs.py [seed]
Camera speed per frame and the alike frames as alike1736.py (10 % of the mean speed). Flicker as the rule reads it on
a text clip (mean abs frame difference, 672x384, of each clip's own stillest 10 % of pixels, last 8 frames left out):
over all frames, over the alike frames with the mask of all frames, and with the mask taken on the alike frames only.
Swim from the background tool's record of the pair (per pair of frames, stock and the arm in stock's mask; the arm in
its own mask has no per-pair series there): over all pairs and over the pairs whose frames move alike."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1736")
import alike1736 as A

seed = sys.argv[1] if len(sys.argv) > 1 else "44"
P = A.D + "/fl1736-sol5d1-vs-fl1736-stock"
ys = {a: A.grey(f"{P}/clips/fl1736-{a}-mos-n243-fx-t-s{seed}-raw.mp4") for a in ("stock", "sol5d1")}
v = {a: A.speed(y) for a, y in ys.items()}
m = (v["stock"] + v["sol5d1"]) / 2
keep = np.abs(v["stock"] - v["sol5d1"]) <= A.TOL * m
n = len(keep)
print(f"seed {seed}: camera px a frame stock {v['stock'].mean():.2f}, arm {v['sol5d1'].mean():.2f}; frames moving alike {int(keep.sum())} of {n}; runs {A.runs(keep)}")
kd = (keep[:-1] & keep[1:])[:-8]
for a, y in ys.items():
    d = np.abs(np.diff(y, axis=0))[:-8]
    mm = d.mean(0)
    still = mm <= np.percentile(mm, 10)
    mk = d[kd].mean(0)
    stillk = mk <= np.percentile(mk, 10)
    print(f"  flicker {a}: all frames {d[:, still].mean():.3f}; alike frames, mask of all frames {d[kd][:, still].mean():.3f}; "
          f"alike frames, mask of the alike frames {d[kd][:, stillk].mean():.3f}; frame differences read {int(kd.sum())} of {len(kd)}")
r = json.loads(open(f"{P}/bg/mos-n243-fx-t-s{seed}.jsonl").readline())
sd, sa = np.array(r["dense"]["series"]), np.array(r["arm"]["series"])
k = len(sd)
kp = np.array([bool(keep[int(j * n / k):int((j + 1) * n / k) + 1].all()) for j in range(k)])
print(f"  swim px a frame (stock's mask): all {k} pairs stock {sd.mean():.3f}, arm {sa.mean():.3f}, ratio {sa.mean() / sd.mean():.3f}; "
      f"alike pairs ({int(kp.sum())}) stock {sd[kp].mean():.3f}, arm {sa[kp].mean():.3f}, ratio {sa[kp].mean() / sd[kp].mean():.3f}; "
      f"record: arm in its own mask {r['arm']['own']['swim_mean']}, ratio {r['ratio_own']}, mask overlap {r['arm']['mask_iou']}, still share stock {r['dense']['static_frac']} arm {r['arm']['static_frac']}")

"""Task 1303: the clip's end beside its other 17-frame decode seams, from full_steps.jsonl.

A clip has 17n+5 frames. Decoded clip k gives frames 17k..17k+16; frames 17k..17k+4 (k >= 1) are a cross-fade of
clip k-1's 5-frame overlap part into clip k's head; the video's last 5 frames (17n..17n+4) are the last clip's
overlap part written as it is. Per clip: the mean step of the 4 pairs inside such a 5-frame zone over the mean
step of the 12 pairs before it ('local'), at the end and as the median over the seams inside the clip.
Usage: python -I seams.py <full_steps.jsonl>
"""
import json
import sys

import numpy as np

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
agg = {}
for r in rows:
    st = np.array(r["steps"])
    frames = r["frames"]
    n = (frames - 5) // 17
    assert 17 * n + 5 == frames, (r["clip"], frames)
    med = float(np.median(st))

    def zone(k):
        inside = st[17 * k : 17 * k + 4]
        before = st[17 * k - 13 : 17 * k - 1]
        return float(inside.mean() / before.mean()), float(st[17 * k - 1] / before.mean())

    mids = [zone(k) for k in range(1, n)]
    mid_in = float(np.median([m[0] for m in mids]))
    mid_min = float(np.min([m[0] for m in mids]))
    mid_join = float(np.median([m[1] for m in mids]))
    end_in, end_join = zone(n)
    lower = sum(1 for m in mids if m[0] <= end_in)
    key = (r["arm"].split()[0] if r["arm"] else "?")
    agg.setdefault(r["arm"], []).append((end_in, mid_in))
    print(f'{r["shape"]:>14} {r["model"]:>11} s{r["seed"]} {r["arm"]:<22} n={frames:3d} '
          f'end: zone/local {end_in:5.2f} join/local {end_join:5.2f} | inner seams ({n - 1:2d}): zone/local median '
          f'{mid_in:5.2f} min {mid_min:5.2f} join {mid_join:5.2f} | seams as low as the end: {lower}')
print()
for arm, v in sorted(agg.items()):
    e = np.array([x[0] for x in v])
    m = np.array([x[1] for x in v])
    print(f'{arm:<22} clips {len(v):2d}  end zone/local median {np.median(e):.2f} (min {e.min():.2f}, max {e.max():.2f})  '
          f'inner seams median {np.median(m):.2f}')

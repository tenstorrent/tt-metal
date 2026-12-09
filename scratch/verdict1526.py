#!/usr/bin/env python3
"""VBench line: per scene and dimension ON's three-seed mean must not be below OFF's. A miss inside
|OFF - DENSE2| is tolerated, one within 3 times it may be pushed, one beyond 3 times it blocks the push.
Input: the VB.txt that fasth3-score wrote (argv 1)."""
import re
import sys

DIMS = ["subject_consistency", "background_consistency", "imaging_quality"]
ARMS = [("flashoff", "OFF"), ("flashon", "ON"), ("flashld", "DENSE2")]
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"(flash(?:off|on|ld))-(mo|sc1)-\S+-s(\d+)\s", line)
    if not m:
        continue
    vals = {d: float(re.search(d + r" ([0-9.]+)", line).group(1)) for d in DIMS}
    rows.setdefault((m.group(2), m.group(1)), []).append((int(m.group(3)), vals))

out = []
verdict_push = True
for scene, name in (("mo", "tracking shot"), ("sc1", "still textured background")):
    out.append(f"scene {scene} ({name}); columns: " + " / ".join(DIMS))
    mean = {}
    for arm, label in ARMS:
        r = rows[(scene, arm)]
        assert len(r) == 3, (scene, arm, len(r))
        for seed, v in r:
            out.append(f"  {label:7s} seed {seed}: " + " / ".join(f"{v[d]:.4f}" for d in DIMS))
        mean[label] = {d: sum(v[d] for _, v in r) / 3 for d in DIMS}
        out.append(f"  {label:7s} mean   : " + " / ".join(f"{mean[label][d]:.4f}" for d in DIMS))
    for d in DIMS:
        diff = mean["ON"][d] - mean["OFF"][d]
        spread = abs(mean["OFF"][d] - mean["DENSE2"][d])
        if diff >= 0:
            v = "HOLD"
        elif -diff <= spread:
            v = "MISS, tolerated (inside the dense spread)"
        elif -diff <= 3 * spread:
            v = "MISS beyond the spread, within 3 times it"
        else:
            v = "MISS beyond 3 times the spread"
            verdict_push = False
        out.append(f"  {d}: ON - OFF {diff:+.4f}; spread |OFF - DENSE2| {spread:.4f}; 3x {3 * spread:.4f}: {v}")
    out.append("")
out.append(
    "VBENCH LINE: "
    + (
        "no miss beyond 3 times the spread"
        if verdict_push
        else "a miss beyond 3 times the dense spread: nothing is pushed; the pairs go to the user"
    )
)
print("\n".join(out))

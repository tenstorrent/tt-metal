"""t1931 job two: two arms of two1931.py compared at each stage border, in call order.
usage: cmp1931.py <out dir> <arm a> <arm b>   (rows.jsonl and the t-<arm>-<name>.npy files of the job)"""
import json
import sys
from pathlib import Path

import numpy as np

root, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
last, clip = {}, {}
for line in open(root / "rows.jsonl"):
    r = json.loads(line)
    if r.get("kind") == "t1931":  # the last try of an arm wins, in its own call order
        last.pop((r["arm"], r["name"]), None)
        last[(r["arm"], r["name"])] = r
    if r.get("kind") == "clip":
        clip[r["arm"]] = r
names = [n for (arm, n) in last if arm == a]
equal, first = 0, None
for n in names:
    ra, rb = last[(a, n)], last.get((b, n))
    if rb is None:
        print(f"{n} | {ra['shape']} | only in {a}")
        continue
    if ra["sha"] == rb["sha"]:
        equal += 1
        print(f"{n} | {ra['shape']} | equal {ra['sha']}")
        continue
    first = first or n
    note = ""
    try:
        x, y = (np.load(root / f"t-{arm}-{n}.npy").astype(np.float64).ravel() for arm in (a, b))
        if x.shape == y.shape:
            pcc = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
            note = f"max abs {float(np.abs(x - y).max()):.6g} mean abs {float(np.abs(x - y).mean()):.6g} pcc {pcc} differing {int((x != y).sum())} of {x.size}"
        else:
            note = f"shapes {x.shape} {y.shape}"
    except Exception as e:  # noqa: BLE001
        note = f"no npy: {e}"
    print(f"{n} | {ra['shape']} | DIFFERS {ra['sha']} {rb['sha']} | {note}")
only_b = [n for (arm, n) in last if arm == b and (a, n) not in last]
print(f"{a} against {b}: {equal} of {len(names)} equal; first that differs: {first}; only in {b}: {only_b}")
for arm in (a, b):
    c = clip.get(arm, {})
    print(f"clip {arm}: frames {c.get('sha')} sound {c.get('sound_sha')} wall {c.get('wall_s')} steps {c.get('steps')} split {c.get('encoder_t_sharded')}")

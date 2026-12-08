#!/usr/bin/env python3
"""pan1465.py <post dir of task 1465> <served label>: RULE.txt line 8 (tracking shot) on seeds 44, 42 and 43.

Reads only records: this task's served 8-step HyperFlow tracking shots (steps/<label>-mos-n243-S-t-s<seed>.json from
steps1429.py, bgkept/<...>-raw.json from bgkept.py), this task's port clips where they exist, and task 1445's records
of the port at 6 forwards and of the author's branch at 6 and 4 forwards. Prints the line as written (largest frame
step over the median under 1.61; kept_min not lower than served's by more than 0.02, served = seed 44) and beside it
the three-seed read of RULE-add-1465.txt (per seed against 1.25 x served's same-seed value; the three-seed mean
against 1.25 x served's mean; kept_min per seed and mean against served's less 0.02).
"""
import json
import os
import sys

R, SL = sys.argv[1], sys.argv[2]
P5 = "/home/smarton/fasth3/data/t1445/post"
SEEDS = (44, 42, 43)
LIMIT = 1.61


def rec(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clip(root, name):
    s, b = rec(f"{root}/steps/{name}.json"), rec(f"{root}/bgkept/{name}-raw.json")
    if not s or not b:
        return None
    return {"step": s["max_over_median"], "at": s.get("step_max_at"), "low": s["min_over_median"], "kept": b["kept_min"],
            "kept4": [b.get(k) for k in ("kept_25", "kept_50", "kept_75", "kept_100")]}


served = {s: clip(R, f"{SL}-mos-n243-S-t-s{s}") for s in SEEDS}
old44 = clip("/home/smarton/fasth3/data/t1429/post", "hffm1-mos-n243-S-t-s44")
ARMS = [
    ("S4h", "the port at 4 forwards, final head (this task)", R, "flashS-mos-n243-f4-t-s{}"),
    ("S6h", "the port at 6 forwards, final head (this task)", R, "flashS-mos-n243-f6-t-s{}"),
    ("S6", "the port at 6 forwards, head 10155687b2b4 (task 1445)", P5, "flashS-mos-n243-f6-t-s{}"),
    ("A6", "the author's branch at 6 forwards (task 1445)", P5, "flashA-mos-n243-f6-t-s{}"),
    ("A4", "the author's branch at 4 forwards (task 1445)", P5, "flashA-mos-n243-f4-t-s{}"),
]


def mean(v):
    return sum(v) / len(v)


def yn(ok):
    return "holds" if ok else "MISS"


print("RULE.txt line 8 (tracking shot from text, 10 s 1344x768) on seeds 44 / 42 / 43")
print("step = largest whole-frame step over the clip's median (steps1429.py); kept = bgkept.py kept_min")
print()
print("served 8-step HyperFlow (this task's job, tree 74d30a3909cd, 8 full-size forwards)")
for s in SEEDS:
    c = served[s]
    if c:
        print(f"  seed {s}: step {c['step']:.2f} at frame {c['at']}  lowest {c['low']:.2f}  kept {c['kept']:.3f}"
              f"  (kept at 25/50/75/100 %: {' '.join(f'{k:.3f}' for k in c['kept4'] if k is not None)})")
    else:
        print(f"  seed {s}: no record")
if old44:
    print(f"  task 1429's seed-44 clip for scale: step {old44['step']:.2f}  kept {old44['kept']:.3f}")
have = [s for s in SEEDS if served[s]]
if len(have) == len(SEEDS):
    sm, km = mean([served[s]["step"] for s in SEEDS]), mean([served[s]["kept"] for s in SEEDS])
    print(f"  three-seed mean: step {sm:.2f} (1.25 x = {1.25 * sm:.2f})  kept {km:.3f} (less 0.02 = {km - 0.02:.3f})")
print()
for tag, title, root, pat in ARMS:
    cs = {s: clip(root, pat.format(s)) for s in SEEDS}
    if not any(cs.values()):
        continue
    print(f"{tag}: {title}")
    for s in SEEDS:
        c, v = cs[s], served[s]
        if not c:
            print(f"  seed {s}: not rendered")
            continue
        line = f"  seed {s}: step {c['step']:.2f} at frame {c['at']}  kept {c['kept']:.3f}"
        line += f" | as written: step under {LIMIT} {yn(c['step'] < LIMIT)}"
        if served[44]:
            line += f", kept >= {served[44]['kept'] - 0.02:.3f} {yn(c['kept'] >= served[44]['kept'] - 0.02)}"
        if v:
            line += (f" | same seed: step limit {1.25 * v['step']:.2f} {yn(c['step'] <= 1.25 * v['step'])},"
                     f" kept >= {v['kept'] - 0.02:.3f} {yn(c['kept'] >= v['kept'] - 0.02)}")
        print(line)
    if all(cs.values()) and len(have) == len(SEEDS):
        am, ak = mean([cs[s]["step"] for s in SEEDS]), mean([cs[s]["kept"] for s in SEEDS])
        print(f"  three-seed mean: step {am:.2f} against {1.25 * sm:.2f} {yn(am <= 1.25 * sm)};"
              f" kept {ak:.3f} against {km - 0.02:.3f} {yn(ak >= km - 0.02)}")
    print()
for s in SEEDS:
    for f in sorted(x for x in os.listdir(R) if x.startswith(f"BG-mos-n243-t-s{s}-")):
        print(f"swim against served, seed {s} ({f}):")
        with open(os.path.join(R, f)) as h:
            print("  " + h.read().strip().replace("\n", "\n  "))

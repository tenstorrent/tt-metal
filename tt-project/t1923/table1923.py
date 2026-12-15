# Task 1923: the table by RULE.txt from <clips>/measures.jsonl (S wall shimmer, F still-area flicker, F23 the same at
# crf 23), on the seeds rendered. Prints the rows, the part comparisons ('calmer' rule), each part's share of the gap
# between a at sharpen 0.25 and d at sharpen 0, and the 'split's look' test of every arm x sharpen against the higher
# of d and e at sharpen 0 on the same seed. Reads only; writes <clips>/table.json.
#   table1923.py <clips folder>
import json
import os
import sys

D = sys.argv[1]
rows = [json.loads(line) for line in open(os.path.join(D, "measures.jsonl")) if line.strip()]
T = {(r["arm"], r["sharpen"], r["seed"]): r for r in rows}
SEEDS = [42, 43, 44]
ARMS = ["a", "a0", "b", "c", "d", "e"]
NAME = {"a": "3+1 Euler, colour keep (as served)", "a0": "3+1 Euler", "b": "3+1 LCM", "c": "3+2 Euler", "d": "3+2 LCM (fh3p2)", "e": "2+2 LCM (fh2p2)"}


def v(arm, sh, k):
    return [T[(arm, sh, s)][k] for s in SEEDS]


def mean(x):
    return sum(x) / len(x)


def calmer(x, xs, y, ys):
    """arm x at sharpen xs against arm y at sharpen ys, by RULE.txt."""
    sx, sy, fx, fy = v(x, xs, "S"), v(y, ys, "S"), v(x, xs, "F"), v(y, ys, "F")
    drop = [(b - a) / b for a, b in zip(sx, sy)]
    f_ok = all(a <= b * 1.03 for a, b in zip(fx, fy))
    if min(drop) >= 0.25 and f_ok:
        w = "much calmer"
    elif min(drop) >= 0.10 and f_ok:
        w = "calmer"
    else:
        w = "no difference by the rule"
    return {"x": f"{x}@{xs}", "y": f"{y}@{ys}", "S_drop_pct": [round(100 * d, 1) for d in drop], "F_ok": f_ok, "verdict": w}


out = {"rows": {}, "parts": {}, "look": {}}
print("arm sharpen | S s42 s43 s44 mean | F | F23")
for arm in ARMS:
    for sh in (0.0, 0.1, 0.25):
        r = {k: v(arm, sh, k) for k in ("S", "F", "F23")}
        out["rows"][f"{arm}@{sh}"] = r
        print(f"{arm:3s} {sh:4.2f} | " + " | ".join(" ".join(f"{x:.3f}" for x in r[k]) + f" ({mean(r[k]):.3f})" for k in ("S", "F", "F23")))

gap = mean(v("a", 0.25, "S")) - mean(v("d", 0.0, "S"))
print(f"\ngap a@0.25 - d@0 (S, mean of seeds): {gap:.4f}")
PARTS = [
    ("export sharpen 0.25 -> 0, arm a", "a", 0.0, "a", 0.25),
    ("export sharpen 0.25 -> 0.10, arm a", "a", 0.1, "a", 0.25),
    ("export sharpen 0.25 -> 0, arm d", "d", 0.0, "d", 0.25),
    ("export sharpen 0.25 -> 0, arm e", "e", 0.0, "e", 0.25),
    ("colour keep off (a -> a0)", "a0", 0.0, "a", 0.0),
    ("refine sampler Euler -> LCM, 3+1 (a0 -> b)", "b", 0.0, "a0", 0.0),
    ("refine sampler Euler -> LCM, 3+2 (c -> d)", "d", 0.0, "c", 0.0),
    ("second forward, Euler (a0 -> c)", "c", 0.0, "a0", 0.0),
    ("second forward, LCM (b -> d)", "d", 0.0, "b", 0.0),
    ("small forwards 2 -> 3 (e -> d)", "d", 0.0, "e", 0.0),
]
for label, x, xs, y, ys in PARTS:
    c = calmer(x, xs, y, ys)
    c["share_of_gap_pct"] = round(100 * (mean(v(y, ys, "S")) - mean(v(x, xs, "S"))) / gap, 0)
    out["parts"][label] = c
    print(f"{label:45s} S drop % per seed {c['S_drop_pct']}  F ok {c['F_ok']}  -> {c['verdict']}; share of gap {c['share_of_gap_pct']:.0f} %")

print("\n'split's look' (numbers only): S, F, F23 <= 1.10 x the higher of d and e at sharpen 0, per seed")
for arm in ARMS:
    for sh in (0.0, 0.1, 0.25):
        res = []
        for i, s in enumerate(SEEDS):
            ok = {}
            for k in ("S", "F", "F23"):
                lim = 1.10 * max(T[("d", 0.0, s)][k], T[("e", 0.0, s)][k])
                ok[k] = round(T[(arm, sh, s)][k] / lim * 1.10, 2)  # ratio to the higher of d and e
            res.append(ok)
        passed = [all(x <= 1.10 for x in r.values()) for r in res]
        out["look"][f"{arm}@{sh}"] = {"ratio": res, "pass_per_seed": passed, "pass": all(passed)}
        print(f"{arm:3s} {sh:4.2f} " + "  ".join("/".join(f"{r[k]:.2f}" for k in ("S", "F", "F23")) for r in res) + f"  pass {passed}")
json.dump(out, open(os.path.join(D, "table.json"), "w"), indent=1)

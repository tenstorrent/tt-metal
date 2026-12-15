# Task 1936: the rows of RULE.txt per arm and seed, from <clips>/measures.jsonl (rows1936.py),
# <clips>/first_frames.jsonl (h3_clip_measures.py first_frames on the u00 exports) and <clips>/bg.jsonl
# (h3_bg_stability.py --pair <full recipe's clip> <arm clip>). Reads only; prints `T1936 TABLE {json}` and text
# lines. The baseline condition is printed first: no arm line is printed while it does not hold.
#   table1936.py <clips folder>
# The LightX2V figure is read per seed (the served LightX2V clip of the same seed). The baseline condition is read
# per seed too: arms are read when it holds on at least 2 of the 3 seeds, and item 1 counts as not met on a seed
# where it does not hold (the stricter reading of RULE.txt, which names no seed count).
# Rule items read here: 1 (sweater and mouth on the k25 export fall by 25 % of the distance from base to our
# LightX2V's figure), 3 (wall S and still-area F not above base by more than 0.01), 4 (detail of frames 0, 8 and
# 24 against the start picture not under base by more than 3 %), 5 (background swim not above base by more than
# 6 %). Item 2 (teeth at 3x) is a look and item 6 (seconds) is known from the forwards: neither is read here.
import json
import os
import sys

D = sys.argv[1]
SEEDS = (42, 43, 44)
LX, BASE = "lx2v-srv", "base"
REFS = (LX, "emfast-srv", "full")

rows = {}
for line in open(os.path.join(D, "measures.jsonl")):
    r = json.loads(line)
    rows[(r["arm"], r["seed"])] = r


def clip_key(path):
    arm, seed = os.path.basename(path).rsplit("-", 1)[0].rsplit("-s", 1)
    return arm, int(seed)


p = os.path.join(D, "first_frames.jsonl")
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        k = clip_key(r["clip"])
        if k in rows:
            rows[k]["detail"] = [round(r["soft"][f], 4) for f in ("0", "8", "24")]
p = os.path.join(D, "bg.jsonl")
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        k = clip_key(r["arm_clip"])
        if k in rows and r.get("valid"):
            rows[k]["swim"] = r["arm"]["swim_mean"]

missing = [f"{a}-s{s}" for a in (LX, BASE) for s in SEEDS if (a, s) not in rows]
if missing:
    sys.exit(f"T1936 TABLE missing rows: {missing}")
cond = {s: {"knit": [rows[(BASE, s)]["S_knit"], rows[(LX, s)]["S_knit"]], "mouth": [rows[(BASE, s)]["S_mouth"], rows[(LX, s)]["S_mouth"]]} for s in SEEDS}
holds = {s: all(c[w][0] > c[w][1] for w in c) for s, c in cond.items()}
print("baseline condition (base above our LightX2V, k25 export; [base, LightX2V]):", json.dumps(cond), "holds:", holds)
if sum(holds.values()) < 2:
    sys.exit("T1936 TABLE the baseline condition does not hold on 2 of 3 seeds: no arm is read")

table = {}
for arm in sorted({a for a, _ in rows} - set(REFS) - {BASE}):
    t = table[arm] = {"seeds": {}, "items": {}}
    for s in SEEDS:
        if (arm, s) not in rows:
            continue
        r, b, x = rows[(arm, s)], rows[(BASE, s)], rows[(LX, s)]
        need = {w: 0.25 * (b[w] - x[w]) for w in ("S_knit", "S_mouth")}
        i = {
            # a seed whose base is not above LightX2V in a window has no distance to count from: item 1 is not met there
            "1": holds[s] and all(b[w] - r[w] >= need[w] for w in need),
            "3": r["S"] <= b["S"] + 0.01 and r["F"] <= b["F"] + 0.01,
            "4": all(a >= 0.97 * c for a, c in zip(r["detail"], b["detail"])) if "detail" in r and "detail" in b else None,
            "5": r["swim"] <= 1.06 * b["swim"] if "swim" in r and "swim" in b else None,
        }
        t["seeds"][s] = {
            "knit": [r["S_knit"], b["S_knit"], x["S_knit"], round(need["S_knit"], 4)],
            "mouth": [r["S_mouth"], b["S_mouth"], x["S_mouth"], round(need["S_mouth"], 4)],
            "wall": [r["S"], b["S"]],
            "F": [r["F"], b["F"]],
            "F23": [r["F23"], b["F23"]],
            "raw": [r.get("raw"), b.get("raw")],
            "u00": [r.get("u00"), b.get("u00")],
            "teeth_px_shimmer": [r["teeth"]["teeth"], b["teeth"]["teeth"]],
            "detail": [r.get("detail"), b.get("detail")],
            "swim": [r.get("swim"), b.get("swim")],
            "items": i,
        }
    for k in ("1", "3", "4", "5"):
        got = [t["seeds"][s]["items"][k] for s in t["seeds"]]
        t["items"][k] = None if None in got else sum(got)
print("T1936 TABLE " + json.dumps({"refs": {f"{a}-s{s}": {k: rows[(a, s)].get(k) for k in ("S", "S_knit", "S_mouth", "F", "F23")} for a in REFS for s in SEEDS if (a, s) in rows}, "arms": table}))
print("arm | seed | knit arm/base/LightX2V (fall needed) | mouth arm/base/LightX2V (fall needed) | wall arm/base | F arm/base | items 1 3 4 5")
for arm, t in table.items():
    for s, v in t["seeds"].items():
        k, m = v["knit"], v["mouth"]
        print(f"{arm} | {s} | {k[0]}/{k[1]}/{k[2]} ({k[3]}) | {m[0]}/{m[1]}/{m[2]} ({m[3]}) | {v['wall'][0]}/{v['wall'][1]} | {v['F'][0]}/{v['F'][1]} | {v['items']}")
    print(f"{arm} | seeds that meet each item (of {len(t['seeds'])}): {t['items']}")

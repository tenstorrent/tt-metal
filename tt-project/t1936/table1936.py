# Task 1936: the rows of RULE.txt per arm and seed, from <clips>/measures.jsonl (rows1936.py), <clips>/shim.txt
# (shim1936.sh: the owner's agent's shim.py on the k25 and rawwin files), <clips>/../shim/served.txt (shim.py on the
# served clips), <clips>/first_frames.jsonl (h3_clip_measures.py first_frames on the u00 exports) and
# <clips>/bg.jsonl (h3_bg_stability.py --pair <full recipe's clip> <arm clip>). Reads only; prints
# `T1936 TABLE {json}` and text lines. The baseline condition is printed first: no arm line is printed while it
# does not hold.
#   table1936.py <clips folder>
# Scale (RULE.txt, line of 12:35 PST 12-15; message ids 6323 and 6330): the sweater, mouth and wall figures of the
# rule are shim.py's at the end pose (frames 215-242), item 1 on the k25 export with the raw figure (rawwin) beside
# it. My own windows (S_knit, S_mouth, S) are printed as a second column labelled mine and decide nothing. A row
# with no shim.py figure gets None for items 1 and 3, never a pass by my windows.
# The LightX2V figure is read per seed (the served LightX2V clip of the same seed). The baseline condition is read
# per seed too: arms are read when it holds on at least 2 of the 3 seeds, and item 1 counts as not met on a seed
# where it does not hold (the stricter reading of RULE.txt, which names no seed count).
# Rule items read here: 1 (sweater and mouth fall by 25 % of the distance from base to our LightX2V's figure),
# 3 (wall and still-area F not above base by more than 0.01), 4 (detail of frames 0, 8 and 24 against the start
# picture not under base by more than 3 %), 5 (background swim not above base by more than 6 %). Item 2 (teeth at
# 3x) is a look and item 6 (seconds) is known from the forwards: neither is read here.
import json
import os
import sys

D = sys.argv[1]
# T1936_SEEDS: the seeds to read, for a folder that has not all three yet (lane1936.sh): a part read, not the rule's
SEEDS = tuple(int(x) for x in os.environ.get("T1936_SEEDS", "42,43,44").split(","))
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

SH = ("sweater", "mouth", "wall", "hair")


def shim_rows(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            f = line.split()
            try:
                v = [float(x) for x in f[1:]]
            except ValueError:
                continue
            if len(v) == 8:
                out[f[0]] = {w: {"end": v[2 * i], "all": v[2 * i + 1]} for i, w in enumerate(SH)}
    return out


shim = {}  # (arm, seed, k25 | rawwin | srv) -> window -> end, all
for name, v in shim_rows(os.path.join(D, "shim.txt")).items():
    stem, var = name[: -len(".mp4")].rsplit("-", 1)
    arm, seed = stem.rsplit("-s", 1)
    shim[(arm, int(seed), var)] = v
served = shim_rows(os.path.join(D, "..", "shim", "served.txt")) or shim_rows("/home/smarton/fasth3/data/t1936/shim/served.txt")  # a lane folder has no shim/ beside it: the served clips' figures are the host's
for s in SEEDS:
    for arm, f in ((LX, f"momo_h3-lightx2v_s{s}.mp4"), ("emfast-srv", f"erosmax_fast_s{s}.mp4")):
        if f in served:
            shim[(arm, s, "srv")] = served[f]


def fig(arm, s, var, part="end"):
    v = shim.get((arm, s, var))
    return None if v is None else {w: v[w][part] for w in SH}


missing = [f"{a}-s{s}" for a in (LX, BASE) for s in SEEDS if (a, s) not in rows]
missing += [f"shim.py {a}-s{s}-{v}" for a, v in ((LX, "srv"), (BASE, "k25")) for s in SEEDS if (a, s, v) not in shim]
if missing:
    sys.exit(f"T1936 TABLE missing rows: {missing} (the rule is read on the shim.py scale only: no arm is read)")
cond = {s: {w: [fig(BASE, s, "k25")[w], fig(LX, s, "srv")[w]] for w in ("sweater", "mouth")} for s in SEEDS}
holds = {s: all(c[w][0] > c[w][1] for w in c) for s, c in cond.items()}
print("baseline condition (shim.py, end pose: base k25 above our served LightX2V; [base, LightX2V]):", json.dumps(cond), "holds:", holds)
print("mine (second column) [base, LightX2V]:", json.dumps({s: {w: [rows[(BASE, s)][w], rows[(LX, s)][w]] for w in ("S_knit", "S_mouth")} for s in SEEDS}))
if sum(holds.values()) < 2:
    sys.exit("T1936 TABLE the baseline condition does not hold on 2 of 3 seeds: no arm is read")

table = {}
for arm in sorted({a for a, _ in rows} - set(REFS) - {BASE}):
    t = table[arm] = {"seeds": {}, "items": {}}
    for s in SEEDS:
        if (arm, s) not in rows:
            continue
        r, b, xm = rows[(arm, s)], rows[(BASE, s)], rows[(LX, s)]
        ka, kb, x = fig(arm, s, "k25"), fig(BASE, s, "k25"), fig(LX, s, "srv")
        need = {w: round(0.25 * (kb[w] - x[w]), 4) for w in ("sweater", "mouth")}
        i = {
            # a seed whose base is not above LightX2V in a window has no distance to count from: item 1 is not met there
            "1": None if ka is None else bool(holds[s] and all(kb[w] - ka[w] >= need[w] for w in need)),
            "3": None if ka is None else bool(ka["wall"] <= kb["wall"] + 0.01 and r["F"] <= b["F"] + 0.01),
            "4": all(a >= 0.97 * c for a, c in zip(r["detail"], b["detail"])) if "detail" in r and "detail" in b else None,
            "5": r["swim"] <= 1.06 * b["swim"] if "swim" in r and "swim" in b else None,
        }
        t["seeds"][s] = {
            "shim_k25_end": {"arm": ka, "base": kb, "lx2v_srv": x, "fall_needed": need},
            "shim_k25_all": {"arm": fig(arm, s, "k25", "all"), "base": fig(BASE, s, "k25", "all"), "lx2v_srv": fig(LX, s, "srv", "all")},
            "shim_raw_end": {"arm": fig(arm, s, "rawwin"), "base": fig(BASE, s, "rawwin")},
            "shim_raw_all": {"arm": fig(arm, s, "rawwin", "all"), "base": fig(BASE, s, "rawwin", "all")},
            "mine": {"knit": [r["S_knit"], b["S_knit"], xm["S_knit"]], "mouth": [r["S_mouth"], b["S_mouth"], xm["S_mouth"]], "wall": [r["S"], b["S"]]},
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
refs = {f"{a}-s{s}": {"shim_end": fig(a, s, "srv") or fig(a, s, "k25"), "mine": {k: rows[(a, s)].get(k) for k in ("S", "S_knit", "S_mouth", "F", "F23")}} for a in REFS for s in SEEDS if (a, s) in rows}
print("T1936 TABLE " + json.dumps({"refs": refs, "arms": table}))
print("shim.py figures at the end pose (frames 215-242) on the k25 export, raw = the rawwin file; mine = my own windows (second column)")
print("arm | seed | sweater arm/base/LightX2V (fall needed), raw arm/base | mouth arm/base/LightX2V (fall needed), raw arm/base | wall arm/base, raw arm/base | mine knit, mouth, wall arm/base | F arm/base | items 1 3 4 5")


def g(d, w):
    return "-" if d is None else d[w]


for arm, t in table.items():
    for s, v in t["seeds"].items():
        k, w, m = v["shim_k25_end"], v["shim_raw_end"], v["mine"]
        cells = [f"{g(k['arm'], x)}/{k['base'][x]}/{k['lx2v_srv'][x]} ({k['fall_needed'][x]}), raw {g(w['arm'], x)}/{g(w['base'], x)}" for x in ("sweater", "mouth")]
        cells.append(f"{g(k['arm'], 'wall')}/{k['base']['wall']}, raw {g(w['arm'], 'wall')}/{g(w['base'], 'wall')}")
        mine = ", ".join(f"{m[x][0]}/{m[x][1]}" for x in ("knit", "mouth", "wall"))
        print(f"{arm} | {s} | {' | '.join(cells)} | mine {mine} | {v['F'][0]}/{v['F'][1]} | {v['items']}")
    print(f"{arm} | seeds that meet each item (of {len(t['seeds'])}): {t['items']}")

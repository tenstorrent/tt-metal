"""t1022: tally of two mirrored whole-frame blind passes (full1022.py sheets) of one arm against their keys, with rule (c2)
(tally3_1022.py for any arm; the T_ names in the output mean the arm).
  python -I tallyarm1022.py <blind folder> <pass> <its mirror pass> <arm>   reads <pass>-ratings.txt and <pass>-key.json; writes tally-<pass>.json
A field names a side (A, B, same, both, none); per seed it becomes the arm, dense, same or both. Combined over the
two passes a seed counts for a clip when both name it, or one names it and the other says same or none; opposite
namings are a side preference; both counts for neither."""
import json, re, sys
d = sys.argv[1]
PA, PB, ARM = sys.argv[2:5]
F = ("overall", "faces", "detail", "softer")
def load(p):
    key, rows = json.load(open(f"{d}/{p}-key.json")), {}
    for line in open(f"{d}/{p}-ratings.txt"):
        m = re.match(r"pair(\d+) \|(.*)", line)
        if not m:
            continue
        k = key[str(int(m.group(1)))]
        f = dict(x.strip().split("=", 1) for x in m.group(2).split("|")[:5])
        rows[k["seed"]] = {x: (k[f[x]] if f[x] in "AB" else f[x]) for x in F} | {
            "pair": int(m.group(1)), "T_side": "A" if k["A"] == ARM else "B", "strength": f["strength"],
            "remark": m.group(2).split("|")[5].strip(), "named_side": {x: f[x] for x in F}}
    return rows
def comb(a, b):
    n = {a, b} - {"same", "none"}
    return "both" if "both" in n else "side" if n == {ARM, "dense"} else n.pop() if n else "same"
P = {p: load(p) for p in (PA, PB)}
out = {"passes": {}, "seeds": {}, "combined": {}}
for p, r in P.items():
    out["passes"][p] = {x: {v: sum(q[x] == v for q in r.values()) for v in (ARM, "dense", "same", "none", "both")} for x in F}
    out["passes"][p]["clearly"] = {v: sum(q["overall"] == v and q["strength"] == "clear" for q in r.values()) for v in (ARM, "dense")}
    out["passes"][p]["side_A_named"] = {x: f"{sum(q['named_side'][x] == 'A' for q in r.values())} of {sum(q['named_side'][x] in 'AB' for q in r.values())}" for x in F}
    print(p, json.dumps(out["passes"][p]))
for s in range(20):
    a, b = P[PA][s], P[PB][s]
    out["seeds"][s] = {x: comb(a[x], b[x]) for x in F} | {"both_passes": {x: a[x] for x in F if a[x] == b[x] and a[x] in (ARM, "dense")},
                       PA: a, PB: b}
    print(f"s{s:<2} " + " ".join(f"{x}={a[x]}/{b[x]}>{out['seeds'][s][x]}" for x in F) + f" | 3 p{a['pair']:02d} T on {a['T_side']}: {a['remark'][:90]} | 3m p{b['pair']:02d}: {b['remark'][:90]}")
for x in F:
    c = [out["seeds"][s][x] for s in range(20)]
    out["combined"][x] = {v: c.count(v) for v in (ARM, "dense", "same", "side", "both")} | {
        "T_in_both_passes": sum(x in out["seeds"][s]["both_passes"] and out["seeds"][s]["both_passes"][x] == ARM for s in range(20)),
        "dense_in_both_passes": sum(x in out["seeds"][s]["both_passes"] and out["seeds"][s]["both_passes"][x] == "dense" for s in range(20))}
T_only = [s for s in range(20) if ARM in (out["seeds"][s]["faces"], out["seeds"][s]["detail"]) and "dense" not in (out["seeds"][s]["faces"], out["seeds"][s]["detail"])]
D_only = [s for s in range(20) if "dense" in (out["seeds"][s]["faces"], out["seeds"][s]["detail"]) and ARM not in (out["seeds"][s]["faces"], out["seeds"][s]["detail"])]
both2 = lambda who: [s for s in range(20) if who in [out["seeds"][s]["both_passes"].get(x) for x in ("faces", "detail")]]
out["c2"] = {"T_only_seeds": T_only, "dense_only_seeds": D_only, "T_in_both_passes": both2(ARM), "dense_in_both_passes": both2("dense"),
             "worse_T": out["combined"]["overall"][ARM], "worse_dense": out["combined"]["overall"]["dense"]}
out["c2"]["miss"] = bool(len(T_only) - len(D_only) >= 3 or len(both2(ARM)) - len(both2("dense")) >= 2 or out["c2"]["worse_T"] - out["c2"]["worse_dense"] >= 5)
print("combined", json.dumps(out["combined"])); print("c2", json.dumps(out["c2"]))
json.dump(out, open(f"{d}/tally-{PA}.json", "w"), indent=1)

"""t1022: tally1022.py for any arm and pair of mirrored crop passes (the T names in the output mean the arm).
  python -I tallycrop1022.py <blind folder> <pass> <its mirror pass> <arm>   (reads <pass>-ratings.txt, <pass>-key.json;
writes tally-<pass>.json and prints the per-seed table). A verdict per seed and pass: worse / same / better for the arm
(overall = the worse picture). Combined: worse when worse in both passes or worse in one and same in the other;
better likewise; 'side' when the two passes name opposite clips (the mirror image of a side preference)."""
import json, re, sys
B, PA, PB, ARM = sys.argv[1:5]
def load(p):
    key = json.load(open(f"{B}/{p}-key.json")); out = {}
    for ln in open(f"{B}/{p}-ratings.txt"):
        m = re.match(r"pair(\d+) \| softer=(\w+) \| artifacts=(\w+) \| overall=(\w+) \| strength=(\w+) \| (.*)", ln.strip())
        k = key[str(int(m.group(1)))]
        who = lambda v: "same" if v == "same" else ("T" if k[v] == ARM else "dense")
        out[k["seed"]] = {"pair": int(m.group(1)), "T_side": "A" if k["A"] == ARM else "B", "softer": who(m.group(2)),
                          "artifacts": who(m.group(3)), "worse": who(m.group(4)), "strength": m.group(5), "note": m.group(6)}
    return out
P = {p: load(p) for p in (PA, PB)}
rec = {"passes": {}, "seeds": {}}
for p, r in P.items():
    c = lambda f, v: sum(x[f] == v for x in r.values())
    rec["passes"][p] = {"T_worse": c("worse", "T"), "same": c("worse", "same"), "dense_worse": c("worse", "dense"),
                        "T_clearly_worse": sum(x["worse"] == "T" and x["strength"] == "clear" for x in r.values()),
                        "dense_clearly_worse": sum(x["worse"] == "dense" and x["strength"] == "clear" for x in r.values()),
                        "T_softer": c("softer", "T"), "dense_softer": c("softer", "dense"),
                        "T_more_artifacts": c("artifacts", "T"), "dense_more_artifacts": c("artifacts", "dense"),
                        "side_A_called_worse": sum((x["worse"] == "T") == (x["T_side"] == "A") and x["worse"] != "same" for x in r.values()),
                        "side_A_called_softer": sum((x["softer"] == "T") == (x["T_side"] == "A") and x["softer"] != "same" for x in r.values())}
    print(p, rec["passes"][p])
comb = {"worse": 0, "same": 0, "better": 0, "side": 0}
for s in range(20):
    a, b = P[PA][s]["worse"], P[PB][s]["worse"]
    v = "same" if a == b == "same" else "side" if {a, b} == {"T", "dense"} else "worse" if "T" in (a, b) else "better"
    comb[v] += 1
    rec["seeds"][s] = {PA: P[PA][s], PB: P[PB][s], "combined": v}
    print(f"s{s:<2} {PA} pair{P[PA][s]['pair']:02d} T on {P[PA][s]['T_side']}: worse={a:5} {P[PA][s]['strength']:6} art={P[PA][s]['artifacts']:5} | "
          f"{PB} pair{P[PB][s]['pair']:02d} T on {P[PB][s]['T_side']}: worse={b:5} {P[PB][s]['strength']:6} art={P[PB][s]['artifacts']:5} | {v}")
rec["combined"] = comb
print("combined", comb)
json.dump(rec, open(f"{B}/tally-{PA}.json", "w"), indent=1)

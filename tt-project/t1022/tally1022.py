"""t1022: unblind the two blind passes of arm T (pass 2 and its mirror 2m) and tally them per seed.
  python -I tally1022.py <blind folder>   (reads pass2-ratings.txt, pass2-key.json, pass2m-ratings.txt, pass2m-key.json;
writes tally.json and prints the per-seed table). A verdict per seed and pass: worse / same / better for the arm
(overall = the worse picture). Combined: worse when worse in both passes or worse in one and same in the other;
better likewise; 'side' when the two passes name opposite clips (the mirror image of a side preference)."""
import json, re, sys
B = sys.argv[1]
def load(p):
    key = json.load(open(f"{B}/{p}-key.json")); out = {}
    for ln in open(f"{B}/{p}-ratings.txt"):
        m = re.match(r"pair(\d+) \| softer=(\w+) \| artifacts=(\w+) \| overall=(\w+) \| strength=(\w+) \| (.*)", ln.strip())
        k = key[str(int(m.group(1)))]
        who = lambda v: "same" if v == "same" else ("T" if k[v] == "T" else "dense")
        out[k["seed"]] = {"pair": int(m.group(1)), "T_side": "A" if k["A"] == "T" else "B", "softer": who(m.group(2)),
                          "artifacts": who(m.group(3)), "worse": who(m.group(4)), "strength": m.group(5), "note": m.group(6)}
    return out
P = {p: load(p) for p in ("pass2", "pass2m")}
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
    a, b = P["pass2"][s]["worse"], P["pass2m"][s]["worse"]
    v = "same" if a == b == "same" else "side" if {a, b} == {"T", "dense"} else "worse" if "T" in (a, b) else "better"
    comb[v] += 1
    rec["seeds"][s] = {"pass2": P["pass2"][s], "pass2m": P["pass2m"][s], "combined": v}
    print(f"s{s:<2} pass2 pair{P['pass2'][s]['pair']:02d} T on {P['pass2'][s]['T_side']}: worse={a:5} {P['pass2'][s]['strength']:6} art={P['pass2'][s]['artifacts']:5} | "
          f"pass2m pair{P['pass2m'][s]['pair']:02d} T on {P['pass2m'][s]['T_side']}: worse={b:5} {P['pass2m'][s]['strength']:6} art={P['pass2m'][s]['artifacts']:5} | {v}")
rec["combined"] = comb
print("combined", comb)
json.dump(rec, open(f"{B}/tally.json", "w"), indent=1)

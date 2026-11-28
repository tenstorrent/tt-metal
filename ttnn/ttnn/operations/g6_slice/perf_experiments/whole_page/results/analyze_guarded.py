"""analyze_guarded.py: the guarded (default) variant's own sweep vs the current op (same session)."""
import json, statistics

P = "generated/meta/g6_slice/bench/p1/"
E = "ttnn/ttnn/operations/g6_slice/perf_experiments/whole_page/"
R = json.load(open(E + "results/whole_page_results.json"))
g = {}
for k in range(3):
    g.update(json.load(open(f"{P}sweep_whole_page_g{k}_new.json")))
for i, o in R.items():
    o["guarded_run"] = g[f"p{i}"]["median"]
    o["ok"] = o["ok"] and g[f"p{i}"]["ok"]
json.dump(R, open(E + "results/whole_page_results.json", "w"), indent=1)
ap = {i: o for i, o in R.items() if o["guard_choice"] != [False, False]}
off = {i: o for i, o in R.items() if o["guard_choice"] == [False, False]}
gm = lambda xs: statistics.geometric_mean(xs)
print(
    "applied",
    len(ap),
    "geo guarded_run/base %.3f" % gm([o["guarded_run"] / o["base"] for o in ap.values()]),
    "(first sweep ab/base %.3f)" % gm([o["guarded"] / o["base"] for o in ap.values()]),
)
print(
    "guard off",
    len(off),
    "geo guarded_run/base %.3f (same program as base: run-to-run noise)"
    % gm([o["guarded_run"] / o["base"] for o in off.values()]),
)
for grp in "ABDE-":
    s = [o for o in ap.values() if o["grp"] == grp]
    if s:
        print(
            grp,
            len(s),
            "geo %.3f" % gm([o["guarded_run"] / o["base"] for o in s]),
            "stock wins before %d after %d"
            % (sum(o["stock"] < o["base"] for o in s), sum(o["stock"] < o["guarded_run"] for o in s)),
        )
print(
    "applied & guarded_run > 1.03 base:",
    [(i, o["base"], o["guarded"], o["guarded_run"]) for i, o in ap.items() if o["guarded_run"] > 1.03 * o["base"]],
)
print(
    "off & |run/base-1|>3%:",
    [(i, o["base"], o["guarded_run"]) for i, o in off.items() if abs(o["guarded_run"] / o["base"] - 1) > 0.03],
)
print("all ok", all(o["ok"] for o in R.values()))
for i in (1478, 1941, 1922, 1454, 1160, 1929, 1474, 730, 709, 710, 827, 1153):
    o = R[str(i)]
    print(
        f"{i}: stock {o['stock']:.0f} base {o['base']:.0f} a {o['a_only'] or '-'} b {o['b_only'] or '-'} ab {o['ab']:.0f} guarded {o['guarded_run']:.0f} choice {o['guard_choice']}"
    )

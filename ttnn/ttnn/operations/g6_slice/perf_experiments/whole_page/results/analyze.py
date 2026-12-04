"""analyze.py: whole_page sweep JSONs -> per-id table (python3 analyze.py; not imported by ttnn: results/ has no __init__)."""
import json, statistics

P = "generated/meta/g6_slice/bench/p1/"
E = "ttnn/ttnn/operations/g6_slice/perf_experiments/whole_page/"


def load(prefix, n, side="new"):
    d = {}
    for k in range(n):
        d.update(json.load(open(f"{P}sweep_{prefix}{k}_{side}.json")))
    return d


base, ab, st = load("whole_page_base", 3), load("whole_page_ab", 3), load("whole_page_st", 3, "stock")
aonly = json.load(open(P + "sweep_whole_page_aonly_new.json"))
bonly = json.load(open(P + "sweep_whole_page_bonly_new.json"))
old = json.load(open(P + "sweep_base_new_all.json"))
sets = json.load(open(E + "sets.json"))
A, B = set(sets["a"]), set(sets["b"])
lg = json.load(open("generated/meta/g6_slice/analysis/loss_groups.json"))
grp = {i: g[0] for g, v in lg.items() for i in v}
rows = {r["idx"]: r for r in json.load(open("generated/meta/g6_slice/analysis/rows.json"))}
out = {}
for k in sorted(base, key=lambda s: int(s[1:])):
    i = int(k[1:])
    va = (aonly if i in B else ab)[k]["median"] if i in A else None  # (a) alone
    vb = (bonly if i in A else ab)[k]["median"] if i in B else None  # (b) alone
    ok = all(x[k]["ok"] for x in (base, ab)) and all(x[k]["ok"] for x in (aonly, bonly) if k in x)
    out[i] = dict(
        grp=grp.get(i, "-"),
        a=i in A,
        b=i in B,
        base=base[k]["median"],
        old_base=old[k]["median"],
        stock=st[k]["median"],
        a_only=va,
        b_only=vb,
        ab=ab[k]["median"],
        ok=ok,
        shape=rows[i]["shape"],
        out=rows[i]["out"],
        dtype=rows[i]["dtype"],
        mem=rows[i]["mem"],
        pages=rows[i]["pages"],
    )
json.dump(out, open(E + "results/whole_page_results.json", "w"), indent=1)


def r(x, y):
    return y / x if x and y else float("nan")


print(
    f"{'id':>5} g ab {'pages':>6} {'stock':>7} {'base':>7} {'a':>7} {'b':>7} {'a+b':>7} ab/base ab/stock ok  shape->out dtype mem"
)
for i, o in out.items():
    print(
        f"{i:>5} {o['grp']} {'a' if o['a'] else ' '}{'b' if o['b'] else ' '} {o['pages']:>6} {o['stock']:>7.0f} {o['base']:>7.0f} "
        f"{o['a_only'] or 0:>7.0f} {o['b_only'] or 0:>7.0f} {o['ab']:>7.0f} {r(o['base'], o['ab']):6.3f} {r(o['stock'], o['ab']):7.3f} {o['ok']} "
        f"{o['shape']}->{o['out']} {o['dtype'][:6]} {o['mem'][-4:]}"
    )


def gm(xs):
    return statistics.geometric_mean(xs) if xs else float("nan")


for lab, sel in [
    ("all", lambda o: True),
    ("A", lambda o: o["grp"] == "A"),
    ("B", lambda o: o["grp"] == "B"),
    ("D", lambda o: o["grp"] == "D"),
    ("nonloss", lambda o: o["grp"] == "-"),
]:
    s = [o for o in out.values() if sel(o)]
    if not s:
        continue
    print(
        lab,
        len(s),
        "geo ab/base %.3f" % gm([o["ab"] / o["base"] for o in s]),
        "a/base(a-set) %.3f" % gm([o["a_only"] / o["base"] for o in s if o["a"]] or [1]),
        "b/base(b-set) %.3f" % gm([o["b_only"] / o["base"] for o in s if o["b"]] or [1]),
        "stock/ab>1(wins) %d/%d -> base wins %d/%d"
        % (sum(o["stock"] > o["ab"] for o in s), len(s), sum(o["stock"] > o["base"] for o in s), len(s)),
    )
print("slower >3%:", [(i, o["base"], o["ab"]) for i, o in out.items() if o["ab"] > 1.03 * o["base"]])
print(
    "a slower >3%:", [(i, o["base"], o["a_only"]) for i, o in out.items() if o["a"] and o["a_only"] > 1.03 * o["base"]]
)
print(
    "b slower >3%:", [(i, o["base"], o["b_only"]) for i, o in out.items() if o["b"] and o["b_only"] > 1.03 * o["base"]]
)
print("all ok:", all(o["ok"] for o in out.values()), len(out))

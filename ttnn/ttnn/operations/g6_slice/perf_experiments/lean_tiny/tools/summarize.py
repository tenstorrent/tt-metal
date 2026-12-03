"""summarize.py: join the lean_tiny chunk sweeps (stock / whole / lean) with the session's base_new sweep."""
import json
import statistics
import sys

P = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/generated/meta/g6_slice"


def load(variant):
    out = {}
    for c in range(8):
        name = f"{P}/bench/p1/sweep_lean_tiny_c{c}{'' if variant == 'stock' else variant}_{'stock' if variant == 'stock' else 'new'}.json"
        out.update(json.load(open(name)))
    return out


def main():
    lean_tag = sys.argv[1] if len(sys.argv) > 1 else "lean"
    st, wh, le = load("stock"), load("whole"), load(lean_tag)
    base = json.load(open(f"{P}/bench/p1/sweep_base_new_all.json"))
    rows = {x["idx"]: x for x in json.load(open(f"{P}/analysis/rows.json"))}
    groups = json.load(open(f"{P}/analysis/loss_groups.json"))
    gof = {}
    for g, ids in groups.items():
        for i in ids:
            gof.setdefault(i, g[0])
    result = {}
    for k in le:
        i = int(k[1:])
        result[i] = dict(
            g=gof.get(i, "guard"),
            stock=st[k]["median"],
            base=base[k]["median"],
            whole=wh[k]["median"],
            lean=le[k]["median"],
            ok=le[k]["ok"] and wh[k]["ok"],
            pages=rows[i]["pages"],
            reg=rows[i]["reg"],
            mem=rows[i]["mem"],
            lay=rows[i]["lay"],
        )
    json.dump(
        result,
        open(f"{P}/../../../ttnn/ttnn/operations/g6_slice/perf_experiments/lean_tiny/results_{lean_tag}.json", "w"),
        indent=0,
    )
    for g in "ABCD" + "g":
        sub = [r for r in result.values() if r["g"] == g]
        if not sub:
            continue

        def gm(key):
            return statistics.geometric_mean([r["stock"] / r[key] for r in sub])

        print(
            f"group {g}: n={len(sub)} ok={all(r['ok'] for r in sub)}  speedup-vs-stock geomean: base={gm('base'):.3f} whole={gm('whole'):.3f} lean={gm('lean'):.3f}"
            f"  lean/whole geomean={statistics.geometric_mean([r['whole']/r['lean'] for r in sub]):.3f}"
            f"  lean<stock: {sum(r['lean'] < r['stock'] for r in sub)}/{len(sub)}  whole<stock: {sum(r['whole'] < r['stock'] for r in sub)}/{len(sub)}"
        )
    print("lean slower than whole by > 3%:")
    for i, r in sorted(result.items()):
        if r["lean"] > 1.03 * r["whole"]:
            print(" ", i, r)
    print("lean still slower than stock:")
    for i, r in sorted(result.items()):
        if r["lean"] > r["stock"]:
            print(" ", i, r)


if __name__ == "__main__":
    main()

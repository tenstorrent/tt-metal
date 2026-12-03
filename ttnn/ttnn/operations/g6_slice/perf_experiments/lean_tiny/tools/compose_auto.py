"""compose_auto.py: the recommended variant (G6L_LEAN=auto, G6L_L1OWN=out, no stream) per id from the measured
sweeps of its two code paths: nc0 (<= 2 cores, and every L1-owner cell) and dyn (> 2 cores)."""
import json
import statistics

P = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/ttnn/ttnn/operations/g6_slice/perf_experiments/lean_tiny/"


def main():
    nc0, dyn, rec = (json.load(open(P + f"results_{t}.json")) for t in ("lean", "dyn", "rec"))
    out = {}
    for i, x in rec.items():
        cores = min(x["pages"], 110)
        if "L1" in x["mem"]:
            v = rec[i]["lean"]  # L1-owner path (no stream code), or the plain lean path for non-owner cells
        elif cores <= 2:
            v = nc0[i]["lean"]
        else:
            v = dyn[i]["lean"]
        out[i] = dict(x, lean=v, ok=x["ok"] and nc0[i]["ok"] and dyn[i]["ok"])
    json.dump(out, open(P + "results_auto.json", "w"), indent=0)
    for g in "ABCDg":
        sub = [r for r in out.values() if r["g"][0] == g]
        gm = lambda a, b: statistics.geometric_mean([r[a] / r[b] for r in sub])
        print(
            f"group {g}: n={len(sub)} ok={all(r['ok'] for r in sub)} stock/base={gm('stock','base'):.3f} "
            f"stock/whole={gm('stock','whole'):.3f} stock/auto={gm('stock','lean'):.3f} whole/auto={gm('whole','lean'):.3f} "
            f"auto<stock {sum(r['lean'] < r['stock'] for r in sub)}/{len(sub)}"
        )
    print("auto > 1.03 x whole:", [(i, r["whole"], r["lean"]) for i, r in out.items() if r["lean"] > 1.03 * r["whole"]])
    print("auto > stock:", [(i, r["stock"], r["lean"]) for i, r in out.items() if r["lean"] > r["stock"]])


if __name__ == "__main__":
    main()

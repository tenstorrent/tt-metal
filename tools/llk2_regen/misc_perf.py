#!/usr/bin/env python3
"""usage: misc_perf.py <timing dir> <commit> [--dry] -- read <name>_ivan.json / <name>_stock.json written by
misc_board_pass.sh and record `regen item perf` per variant (tail_* files go to the mcast tail item); prints a table."""
import glob, json, os, subprocess, sys

REGEN = "/localdev/pmilenkovic/llk2-model-regen/bin/regen"
RUN = "/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106"
TAIL = "k:matmul_mcast_tail_reservation_eec1acaf"
d, commit = sys.argv[1], sys.argv[2]
dry = "--dry" in sys.argv


def load(p):
    try:
        r = json.load(open(p))
    except Exception:
        return None
    if isinstance(r, list):
        r = r[0] if r else None
    if r and "a" in r and "b" in r and r.get("diff_pct") is not None:
        return r
    return None


names = sorted({os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(os.path.join(d, "*_ivan.json"))})
for n in names:
    iv, st = load(os.path.join(d, n + "_ivan.json")), load(os.path.join(d, n + "_stock.json"))
    if not iv:
        print(f"{n}: no ivan result")
        continue
    item = TAIL if n.startswith("tail_") else (iv.get("meta") or {}).get("kernel")
    b = iv["b"]
    vals = [
        f"vs_llk1_ivan_pct={iv['diff_pct']:.2f}",
        f"median_us={b['median_ns'] / 1e3:.2f}",
        f"range={b['min_ns'] / 1e3:.2f}-{b['max_ns'] / 1e3:.2f}",
        f"llk1_ivan_median_us={iv['a']['median_ns'] / 1e3:.2f}",
        "basis=traced_shape_P150",
        f"commit={commit}",
    ]
    if st:
        vals.insert(1, f"vs_llk1_stock_pct={st['diff_pct']:.2f}")
    print(n, item, " ".join(vals))
    if not dry and item:
        subprocess.run([REGEN, "item", "perf", RUN, item, *vals], check=False)

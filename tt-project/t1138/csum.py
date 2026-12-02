"""t1138: coef.jsonl as a table: each adapter's coefficient <X, delta>/<delta, delta> in E (non-low-step - base) and
F (low-step - base), on its own block ("same") and on two other blocks' deltas ("null"). Usage: csum.py coef.jsonl"""
import json
import statistics
import sys

SHORT = {"lightx2v_fl2v_4step_v1.3": "lx13", "lightx2v_fl2v_4step_v1.2": "lx12", "lightx2v_fl2v_4step_v1.0": "lx10",
         "lightx2v_ref2v_4step_v1.0": "lxr4", "lightx2v_ref2v_8step_v1.0": "lxr8", "hyperflow_8step_v1.0": "hf",
         "fasth3_dense_4step_v1": "fhd", "fasth3_vsa_4step_v1": "fhv"}
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if "target" in r]
names = list(SHORT)
print("target".ljust(38), " ".join(f"{SHORT[n]:>13s}" for n in names), "  (F same / max |null|)")
agg = {n: {"E": [], "F": [], "nullF": [], "nullE": []} for n in names}
for r in rows:
    cells = []
    for n in names:
        a = r["adapters"].get(n)
        if a is None:
            cells.append(" " * 13)
            continue
        nulls = [v for k, v in a.items() if k.startswith("null")]
        cells.append(f"{a['same']['F']:+6.2f}/{max(abs(v['F']) for v in nulls):5.2f} ")
        agg[n]["E"].append(a["same"]["E"]); agg[n]["F"].append(a["same"]["F"])
        agg[n]["nullF"] += [v["F"] for v in nulls]; agg[n]["nullE"] += [v["E"] for v in nulls]
    print(r["target"].replace("transformer_blocks.", "b").ljust(38), " ".join(cells))
print(f"\nover {len(rows)} weights: median coefficient on its own block, and the null spread (median |null|, max |null|)")
for n in names:
    g = agg[n]
    if not g["F"]:
        continue
    print(f"  {SHORT[n]:5s} F median {statistics.median(g['F']):+.3f} (min {min(g['F']):+.2f}, max {max(g['F']):+.2f}; "
          f"null median| {statistics.median(abs(v) for v in g['nullF']):.3f} max| {max(abs(v) for v in g['nullF']):.2f})   "
          f"E median {statistics.median(g['E']):+.3f} (min {min(g['E']):+.2f}, max {max(g['E']):+.2f}; "
          f"null median| {statistics.median(abs(v) for v in g['nullE']):.3f} max| {max(abs(v) for v in g['nullE']):.2f})")

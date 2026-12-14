#!/usr/bin/env python3
"""t1909: a short table from the device job's rows (loc.jsonl of drive1909.py). Usage: rows1909.py <loc.jsonl>"""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
FIELDS = [f"{k}_ch{c}" for k in ("proj", "mean", "logs") for c in (0, 1)]


def cell(row):  # "equal" or the unequal fields with their counts
    bad = [f"{f}:{row[f].get('values_differing', '?')}/{row[f].get('values', '?')} max {row[f].get('max_abs', '?')}"
           for f in FIELDS if f in row and not row[f]["equal"]]
    return "equal" if not bad else "; ".join(bad)


for r in rows:
    k = r.get("kind")
    if k == "load":
        print("LOAD", {n: r.get(n) for n in ("sha", "job", "t_factor", "device_params", "core_grid",
                                             "committed_config", "cases_done_before")})
    elif k == "input":
        print("INPUT", r["case"], r["samples"], "own hops", r["own_hops"], r["role"], r["sha256"][:12])
    elif k == "run":
        ops = [(o.get("op"), o.get("padded_in"), o.get("new_programs")) for o in r["proj_ops"]]
        print("RUN", r["case"], r["run"], "ops", ops, "new programs", r["new_programs"], "proj", r["proj_out"],
              [s[:12] for s in r["proj_sha256"]], "mean", r["mean_sha256"][:12], "logs", r["logs_sha256"][:12])
    elif k == "ab":
        print("AB", r["case"], r["when"], "fixed vs own:", cell(r))
    elif k == "own":
        print("OWN", r["case"], "arm", r["arm"], r["what"] + ":", cell(r))
    elif k == "saved":
        print("SAVED", r["case"], r["run"], "vs", r["against"] + ":", cell(r))
    elif k in ("note", "error", "case_done", "prov_end"):
        print(k.upper(), {n: v for n, v in r.items() if n != "kind"})
ops = {json.dumps(o.get("config"), sort_keys=True) for r in rows if r.get("kind") == "run" for o in r["proj_ops"]}
print("CONFIGS seen at proj:", len(ops))
for o in sorted(ops):
    print("  ", o[:300])

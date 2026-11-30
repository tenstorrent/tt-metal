#!/usr/bin/env python3
"""usage: memprobe_summary.py OUT_CSV  -> per-case peaks as JSON on stdout (GiB)"""
import csv
import json
import sys

GIB = 1024 * 1024
rows = list(csv.DictReader(open(sys.argv[1])))
cases = {}
for r in rows:
    c = r["case"] or "(none)"
    d = cases.setdefault(c, {"samples": 0})
    d["samples"] += 1
    for k in (
        "used",
        "anon",
        "cache",
        "shmem",
        "mapped",
        "hugetlb",
        "swap",
        "t_rss",
        "t_anon",
        "t_file",
        "t_shmem",
        "t_hwm",
    ):
        v = int(r[k]) / GIB
        d[k] = max(d.get(k, 0), v)
    d["psi_some"] = max(d.get("psi_some", 0), float(r["psi_some"]))
overall = {
    k: max(c.get(k, 0) for c in cases.values())
    for k in ("used", "anon", "cache", "swap", "t_rss", "t_anon", "t_hwm", "psi_some")
}
print(json.dumps({"cases": cases, "overall": overall}, indent=1))

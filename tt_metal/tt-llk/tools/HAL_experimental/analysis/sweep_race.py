#!/usr/bin/env python3
"""Race end point for a finished arm, computed the same way for every arm from its own saved perf sweeps:
per perf test, sum of TILE_LOOP L1_TO_L1 cycles over configs present in both its baseline and final sweep,
then (1 - after/before) averaged over the whole perf suite. Tests whose gain comes from SFPU code changes are counted as 0.
Read-only on the arm repos. Usage: EXP=... sweep_race.py <arm>   -> writes $EXP/<arm>/sweep_race.json
"""
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import halx_env  # noqa: E402

arm = sys.argv[1]
A = os.path.join(halx_env.need("EXP")[0], arm)
L = f"{A}/repo/tt_metal/tt-llk"
R = os.environ.get("RUNS_DIR", f"{L}/perf_data/runs")
tests = sorted(
    os.path.basename(p)[:-3] for p in glob.glob(f"{L}/tests/python_tests/perf_*.py")
)

pairs = [("baseline__", "final__"), ("base_", "final_"), ("base-", "fin-")]
if os.environ.get("BASE_PREFIX"):
    pairs = [(os.environ["BASE_PREFIX"], os.environ["FINAL_PREFIX"])]
elif os.environ.get("FINAL_PREFIX"):
    pairs = [(b, os.environ["FINAL_PREFIX"]) for b, _ in pairs]
bp, fp = next(
    (
        (b, f)
        for b, f in pairs
        if glob.glob(f"{R}/{b}perf_*") and glob.glob(f"{R}/{f}perf_*")
    ),
    (None, None),
)
if bp is None:
    sys.exit(f"{arm}: no baseline/final sweep dirs in {R}")

# SFPU code the agent changed: perf tests that exercise it are counted as 0
root = subprocess.run(
    ["git", "-C", L, "rev-list", "--max-parents=0", "HEAD"],
    capture_output=True,
    text=True,
).stdout.split()[0]
changed = subprocess.run(
    ["git", "-C", L, "diff", "--name-only", root, "HEAD"],
    capture_output=True,
    text=True,
).stdout.split()
sfpu_files = [
    f
    for f in changed
    if "/sfpu/" in f or os.path.basename(f).startswith("ckernel_sfpu")
]
stems = {re.sub(r"^ckernel_sfpu_|\.h$", "", os.path.basename(f)) for f in sfpu_files}
excluded = sorted(t for t in tests if any(s and s in t for s in stems))

META = {
    "marker",
    "test_name",
    "commit_sha",
    "arch",
    "run_id",
    "timestamp",
    "pipeline",
    "pr_number",
}


def load(prefix, t):
    f = glob.glob(f"{R}/{prefix}{t}/*.parquet")
    return pd.read_parquet(f[0]) if f else None


per, skipped = {}, []
for t in tests:
    b, f = load(bp, t), load(fp, t)
    if b is None or f is None:
        skipped.append(t)
        continue
    b, f = b[b.marker == "TILE_LOOP"], f[f.marker == "TILE_LOOP"]
    keys = [
        c
        for c in b.columns
        if c in f.columns and c not in META and not c.startswith(("mean(", "std("))
    ]
    bb = (
        b[keys + ["mean(L1_TO_L1)"]]
        .astype({k: str for k in keys})
        .groupby(keys, dropna=False)
        .mean()
    )
    ff = (
        f[keys + ["mean(L1_TO_L1)"]]
        .astype({k: str for k in keys})
        .groupby(keys, dropna=False)
        .mean()
    )
    m = bb.join(ff, lsuffix="_b", rsuffix="_f", how="inner").dropna()
    if m.empty or m["mean(L1_TO_L1)_b"].sum() <= 0:
        skipped.append(t)
        continue
    before, after = m["mean(L1_TO_L1)_b"].sum(), m["mean(L1_TO_L1)_f"].sum()
    per[t] = {
        "configs": len(m),
        "before": before,
        "after": after,
        "delta_pct": (after / before - 1) * 100,
    }

gain = {t: (0.0 if t in excluded else -v["delta_pct"]) for t, v in per.items()}
out = {
    "arm": arm,
    "baseline_prefix": bp,
    "final_prefix": fp,
    "n_tests": len(tests),
    "suite_avg_pct": sum(gain.values()) / len(tests),
    "tests_faster_2pct": sum(1 for v in gain.values() if v >= 2),
    "tests_faster": sum(1 for v in gain.values() if v > 0.05),
    "excluded_sfpu": excluded,
    "sfpu_files_changed": sfpu_files,
    "missing": skipped,
    "per_test": per,
}
json.dump(out, open(f"{A}/sweep_race.json", "w"), indent=1)
print(
    f"{arm}: {out['suite_avg_pct']:.2f}% avg over {len(tests)} tests; {out['tests_faster_2pct']} tests >=2% faster; "
    f"excluded {excluded}; missing {len(skipped)}: {skipped[:8]}"
)

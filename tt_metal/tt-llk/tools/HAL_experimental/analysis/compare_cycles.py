#!/usr/bin/env python3
"""Per perf test, TILE_LOOP L1_TO_L1 cycles of each arm's baseline and final sweep, on configs present in all of them,
as % of the TT/TTI baseline (=100). Read-only. Writes $OUT_DIR/cmp_cycles.json for gen_page.
Arms are included once they have sweep_race.json (finished or first-stopped). SFPU-optimized tests are excluded.
"""
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import halx_env  # noqa: E402

EXP, EXP_OPUS_HAL, SWEEP_BACKUP, OUT_DIR = halx_env.need(
    "EXP", "EXP_OPUS_HAL", "SWEEP_BACKUP", "OUT_DIR"
)
ARMS = [
    ("tt", "TT/TTI · Fable", f"{EXP}/tt"),
    ("hal", "HAL · Fable", f"{EXP}/hal"),
    ("opus", "HAL · Opus 5.5", f"{EXP_OPUS_HAL}/hal"),
]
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

BK = {"hal": f"{SWEEP_BACKUP}/fable_hal", "opus": f"{SWEEP_BACKUP}/opus_hal"}
# Fable HAL's own perf runs pruned its oldest run dirs (the framework keeps a bounded number), so most of its baseline
# sweep is gone: its per-kernel numbers were frozen from the last complete computation (v56 page) when needed.
FROZEN = {
    r["test"]: r
    for r in json.load(open(halx_env.HALX_DIR / "results" / "cmp_cycles_v56.json"))[
        "rows"
    ]
}


def tl(path, backup=None):
    f = glob.glob(path + "/*.parquet") or (
        glob.glob(f"{backup}/{os.path.basename(path)}/*.parquet") if backup else []
    )
    if not f:
        return None
    d = pd.read_parquet(f[0])
    d = d[d.marker == "TILE_LOOP"]
    keys = [
        c for c in d.columns if c not in META and not c.startswith(("mean(", "std("))
    ]
    s = (
        d[keys + ["mean(L1_TO_L1)"]]
        .astype({k: str for k in keys})
        .groupby(keys, dropna=False)["mean(L1_TO_L1)"]
        .mean()
    )
    s.index = s.index.map(
        lambda t: "|".join(
            f"{k}={v}" for k, v in zip(keys, t) if v not in ("None", "nan")
        )
    )
    return s


arms, excluded = [], set()
for key, label, A in ARMS:
    sj = f"{A}/sweep_race.json"
    if not os.path.exists(sj):
        continue
    sw = json.load(open(sj))
    excluded |= set(sw.get("excluded_sfpu", []))
    if sw.get("kind") == "checkpoint":
        label += " (checkpoint, still running)"
    arms.append(
        (
            key,
            label,
            f"{A}/repo/tt_metal/tt-llk/perf_data/runs",
            sw["baseline_prefix"],
            sw["final_prefix"],
        )
    )
tests = sorted(
    os.path.basename(p)[:-3]
    for p in glob.glob(f"{EXP}/tt/repo/tt_metal/tt-llk/tests/python_tests/perf_*.py")
)
rows, missing = [], []
for t in tests:
    if t in excluded:
        continue
    series = {}
    for key, label, R, bp, fp in arms:
        b, f = tl(f"{R}/{bp}{t}", BK.get(key)), tl(f"{R}/{fp}{t}", BK.get(key))
        if b is not None and f is not None:
            series[key + "_base"], series[key + "_final"] = b, f
    name = t.removeprefix("perf_")
    fr = FROZEN.get(name)
    frozen = (
        "hal_base" not in series
        and any(k == "hal" for k, *_ in arms)
        and fr is not None
    )
    if "tt_base" not in series or len(series) + 2 * frozen < 2 * len(arms):
        missing.append(t)
        continue
    m = pd.concat(series, axis=1, join="inner").dropna()
    if m.empty or m.tt_base.sum() <= 0 or (frozen and len(m) != fr["configs"]):
        missing.append(t)
        continue
    ref = m.tt_base.sum()
    r = {"test": name, "configs": len(m)}
    for c in m.columns:
        r[c] = round(m[c].sum() / ref * 100, 2)
    if frozen:
        r["hal_base"], r["hal_final"], r["hal_frozen"] = (
            fr["hal_base"],
            fr["hal_final"],
            True,
        )
    rows.append(r)
summ = {}
for c in [c for c in rows[0] if c.endswith(("_base", "_final"))]:
    if c not in ("test", "configs", "hal_frozen"):
        summ[c] = round(sum(r[c] for r in rows) / len(rows), 2)
out = {
    "arms": [{"key": k, "label": l} for k, l, *_ in arms],
    "rows": rows,
    "mean": summ,
    "excluded_sfpu": sorted(excluded),
    "missing": missing,
}
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(out, open(f"{OUT_DIR}/cmp_cycles.json", "w"), indent=1)
print(
    len(rows), "tests;", summ, "; excluded", sorted(excluded), "; missing", len(missing)
)

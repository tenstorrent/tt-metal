# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summarize the ops report written by ``profile_decode.py``: device kernel time per decode step, per layer part, and
every op of the step in order (mean over the profiled steps, one device).

Marker ops: NEG starts a step, ABS a layer, LOG / SIN bracket the attention and MLP bodies, COS starts the LM head.
Parts: ``embed`` (embedding + position inputs), per layer ``norm`` (input norm + residual add), ``attn``,
``reduce+norm`` (the attention all-reduce, the post norm + residual add), ``mlp``, ``reduce`` (its all-reduce), then
``head`` (final norm, LM head, all-gather, argmax, next packet).

    ./python_env/bin/python models/experimental/glm53/tests/decode/summarize_decode_profile.py [csv] [--device ID]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KERNEL = "DEVICE KERNEL DURATION [ns]"
PARTS = ["norm", "attn", "reduce+norm", "mlp", "reduce"]
MARKERS = ("NEG", "ABS", "LOG", "SIN", "COS")


def latest_report() -> Path:
    return sorted(Path("generated/profiler/reports").glob("*/ops_perf_results_*.csv"))[-1]


def marker(row) -> str | None:
    if row["OP CODE"] != "UnaryDeviceOperation" or not isinstance(row["ATTRIBUTES"], str):
        return None
    for name in MARKERS:
        if f"UnaryOpType::{name}" in row["ATTRIBUTES"]:
            return name
    return None


def dims(row, i) -> str:
    out = []
    for a in "WZYX":
        v = row.get(f"INPUT_{i}_{a}_PAD[LOGICAL]")
        if not isinstance(v, str):
            return ""
        out.append(v.split("[")[-1].rstrip("]"))
    while len(out) > 2 and out[0] == "1":
        out.pop(0)
    return "x".join(out)


def label(df: pd.DataFrame) -> pd.DataFrame:
    step, layer, part, bodies = -1, -1, "pre", 0
    tags = []
    for _, row in df.iterrows():
        m = marker(row)
        if m == "NEG":
            step, layer, part = step + 1, -1, "embed"
        elif m == "ABS":
            layer, part, bodies = layer + 1, "norm", 0
        elif m == "LOG":
            part = "attn" if bodies == 0 else "mlp"
        elif m == "SIN":
            part, bodies = ("reduce+norm" if bodies == 0 else "reduce"), bodies + 1
        elif m == "COS":
            layer, part = -2, "head"
        tags.append((m, step, layer, part))
    t = pd.DataFrame(tags, columns=["marker", "step", "layer", "part"], index=df.index)
    d = pd.concat([df, t], axis=1)
    d = d[d["marker"].isna() & (d["step"] >= 0)].copy()
    d["seq"] = d.groupby("step").cumcount()  # op index within the step (same graph every step)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--device", type=int)
    ap.add_argument("--skip-first", action="store_true", help="drop step 0 (one-time per-step setup, compile)")
    ap.add_argument("--show-layers", default="0", help="layers whose ops to list: comma list or all")
    args = ap.parse_args()
    path = args.csv or latest_report()
    cols = ["OP CODE", "DEVICE ID", "ATTRIBUTES", "DEVICE FW START CYCLE", KERNEL, "CORE COUNT"]
    cols += [f"INPUT_{i}_{a}_PAD[LOGICAL]" for i in range(3) for a in "WZYX"]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    print(f"report: {path}")

    per_dev = {
        dev: label(d.sort_values("DEVICE FW START CYCLE").reset_index(drop=True)) for dev, d in raw.groupby("DEVICE ID")
    }
    print("\nkernel time per step [ms] by device:")
    tab = pd.DataFrame({dev: d.groupby("step")[KERNEL].sum() / 1e6 for dev, d in per_dev.items()})
    tab["ops"] = per_dev[min(per_dev)].groupby("step").size()
    print(tab.round(3).to_string())

    dev = args.device if args.device is not None else min(per_dev)
    d = per_dev[dev]
    if args.skip_first:
        d = d[d["step"] > d["step"].min()].copy()
    n = d["step"].nunique()
    d["us"] = d[KERNEL] / 1e3
    print(f"\n== device {dev}, mean of {n} steps ==")

    def where(r):
        return r["part"] if r["layer"] < 0 else f"L{r['layer']} {r['part']}"

    piv = d[d["layer"] >= 0].pivot_table(index="layer", columns="part", values="us", aggfunc="sum") / n
    piv = piv.reindex(columns=PARTS)
    piv["total"] = piv.sum(axis=1)
    piv.index = [f"L{i}" for i in piv.index]
    for p in ("embed", "head"):
        piv.loc[p, "total"] = d.loc[d["part"] == p, "us"].sum() / n
    step_total = piv["total"].sum()
    piv.loc["all layers", PARTS] = piv.loc[[i for i in piv.index if i.startswith("L")], PARTS].sum()
    piv.loc["all layers", "total"] = piv.loc["all layers", PARTS].sum()
    piv.loc["step", "total"] = step_total
    print("\nkernel time per part [us]:")
    print(piv.round(1).fillna("").to_string())

    g = d.groupby("seq").agg(
        us=("us", "mean"),
        op=("OP CODE", "first"),
        layer=("layer", "first"),
        part=("part", "first"),
        cores=("CORE COUNT", "first"),
    )
    first = d[d["step"] == d["step"].min()].set_index("seq")
    g["in0"] = first.apply(lambda r: dims(r, 0), axis=1)
    g["in1"] = first.apply(lambda r: dims(r, 1), axis=1)
    g["where"] = g.apply(where, axis=1)

    print("\nby op code, whole step [us]:")
    by = g.groupby("op").agg(us=("us", "sum"), count=("us", "size")).sort_values("us", ascending=False)
    by["share"] = by["us"] / by["us"].sum() * 100
    for op, r in by.iterrows():
        print(f"  {op.replace('DeviceOperation', ''):40s} {r['us']:9.1f} us  {r['count']:4.0f} ops  {r['share']:5.1f}%")

    wanted = set(g["layer"]) if args.show_layers == "all" else {int(v) for v in args.show_layers.split(",")}
    show = g[(g["layer"] < 0) | g["layer"].isin(wanted)]
    print(f"\nevery op of layers {sorted(l for l in wanted if l >= 0)} (and any embedding / head), in order [us]:")
    cur = None
    for s, r in show.iterrows():
        if r["where"] != cur:
            cur = r["where"]
            tot = show.loc[show["where"] == cur, "us"].sum()
            print(f"  -- {cur}: {tot:.1f} us")
        print(
            f"  {s:4d} {r['us']:8.1f}  {r['op'].replace('DeviceOperation', ''):38s} cores={r['cores']:<3.0f} "
            f"{r['in0']:>22s} {r['in1']:>22s}"
        )


if __name__ == "__main__":
    main()

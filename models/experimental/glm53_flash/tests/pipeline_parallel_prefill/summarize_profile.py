# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summarize the ops report written by ``profile_layers.py``: device kernel time per phase, layer and sublayer part.

The marker ops ``profile_layers.py`` inserts split each device's op stream: NEG starts a phase (a prefill chunk or a
decode step), ABS starts a layer, and inside a layer LOG / SIN bracket the attention and MLP bodies, giving the parts
``attn.pre`` (hyperconnection pre + norm), ``attn``, ``hc.mid`` (attention hyperconnection post, MLP hyperconnection
pre + norm), ``ffn`` and ``ffn.post`` (MLP hyperconnection post). Phase 0 is the prefill chunk, the rest are decode
steps.

    ./python_env/bin/python models/experimental/glm53_flash/tests/pipeline_parallel_prefill/summarize_profile.py \\
        [ops_perf_results.csv] [--device ID] [--top N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KERNEL = "DEVICE KERNEL DURATION [ns]"
PARTS = ["attn.pre", "attn", "hc.mid", "ffn", "ffn.post"]
LAYER_KIND = {0: "KDA+MLP", 1: "KDA+MLP", 2: "KDA+MLP", 3: "MLA+MoE", 4: "KDA+MoE", 5: "KDA+MoE", 6: "KDA+MoE"}


def latest_report() -> Path:
    return sorted(Path("generated/profiler/reports").glob("*/ops_perf_results_*.csv"))[-1]


def marker(row) -> str | None:
    if row["OP CODE"] != "UnaryDeviceOperation" or not isinstance(row["ATTRIBUTES"], str):
        return None
    for name in ("NEG", "ABS", "LOG", "SIN"):
        if f"UnaryOpType::{name}" in row["ATTRIBUTES"]:
            return name
    return None


def shape(row, i) -> str:
    y, x = row.get(f"INPUT_{i}_Y_PAD[LOGICAL]"), row.get(f"INPUT_{i}_X_PAD[LOGICAL]")
    if not isinstance(y, str) or not isinstance(x, str):
        return ""
    return f"{y.split('[')[-1].rstrip(']')}x{x.split('[')[-1].rstrip(']')}"


def label(df: pd.DataFrame) -> pd.DataFrame:
    """Tag every op with (phase, layer, part); markers themselves are dropped."""
    phase, layer, part, bodies = -1, -1, "setup", 0
    tags = []
    for _, row in df.iterrows():
        m = marker(row)
        if m == "NEG":
            phase, layer, part = phase + 1, -1, "setup"
        elif m == "ABS":
            layer, part, bodies = layer + 1, "attn.pre", 0
        elif m == "LOG":
            part = "attn" if bodies == 0 else "ffn"
        elif m == "SIN":
            part, bodies = ("hc.mid" if bodies == 0 else "ffn.post"), bodies + 1
        tags.append((m, phase, layer, part))
    t = pd.DataFrame(tags, columns=["marker", "phase", "layer", "part"], index=df.index)
    return pd.concat([df, t], axis=1).query("marker.isna()", engine="python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", type=Path)
    ap.add_argument("--device", type=int)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()
    path = args.csv or latest_report()
    cols = ["OP CODE", "DEVICE ID", "ATTRIBUTES", "DEVICE FW START CYCLE", KERNEL, "CORE COUNT"]
    cols += [f"INPUT_{i}_{a}_PAD[LOGICAL]" for i in range(2) for a in "YX"]
    raw = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
    print(f"report: {path}")

    per_device = {}
    for dev, d in raw.groupby("DEVICE ID"):
        per_device[dev] = label(d.sort_values("DEVICE FW START CYCLE").reset_index(drop=True))
    n_phases = max(int(d["phase"].max()) + 1 for d in per_device.values())
    n_dec = n_phases - 1
    measured = {0: "prefill"} | {1 + k: f"decode{k}" for k in range(n_dec)}

    print("\nkernel time per phase [ms] by device (0 = prefill chunk, then decode steps):")
    tab = pd.DataFrame({dev: d.groupby("phase")[KERNEL].sum() / 1e6 for dev, d in per_device.items()})
    tab["ops"] = per_device[min(per_device)].groupby("phase").size()
    print(tab.round(2).to_string())

    dev = args.device if args.device is not None else min(per_device)
    d = per_device[dev]
    d = d[d["phase"].isin(measured)].copy()
    d["kind"] = d["phase"].map(lambda p: "prefill" if measured[p] == "prefill" else "decode")
    d["ms"] = d[KERNEL] / 1e6
    print(f"\n== device {dev} ==")

    for kind, g in d.groupby("kind", sort=False):
        n = 1 if kind == "prefill" else n_dec
        print(f"\n--- {kind}: kernel time [ms]{' (mean of %d steps)' % n if n > 1 else ''} ---")
        piv = g.pivot_table(index="layer", columns="part", values="ms", aggfunc="sum").reindex(
            columns=["setup"] + PARTS
        )
        piv = (piv / n).dropna(axis=1, how="all")
        piv["total"] = piv.sum(axis=1)
        piv.index = [("setup" if i < 0 else f"L{i} {LAYER_KIND.get(i, '')}") for i in piv.index]
        piv.loc["sum"] = piv.sum()
        print(piv.round(3).to_string())

        g = g[g["layer"] >= 0].copy()
        g["lkind"] = g["layer"].map(LAYER_KIND)
        g["block"] = g["lkind"] + " " + g["part"].replace({"attn.pre": "hc", "hc.mid": "hc", "ffn.post": "hc"})
        print(f"\n{kind}: top op codes per block [ms per layer per step]")
        nl = g.groupby("lkind")["layer"].nunique()
        blk = g.groupby(["block", "OP CODE"]).agg(ms=("ms", "sum"), count=("ms", "size")).reset_index()
        blk["lkind"] = blk["block"].str.split(" ").str[0]
        blk["ms"] = blk["ms"] / blk["lkind"].map(nl) / n
        blk["count"] = blk["count"] / blk["lkind"].map(nl) / n
        for b, bb in blk.groupby("block"):
            bb = bb.sort_values("ms", ascending=False)
            tot = bb["ms"].sum()
            top = ", ".join(
                f"{r['OP CODE'].replace('DeviceOperation', '')} {r['ms']:.3f}({r['count']:.0f})"
                for _, r in bb.head(5).iterrows()
            )
            print(f"  {b:22s} {tot:8.3f} ms  {bb['count'].sum():5.0f} ops | {top}")

        g["in0"] = g.apply(lambda r: shape(r, 0), axis=1)
        g["in1"] = g.apply(lambda r: shape(r, 1), axis=1)
        top = g.sort_values("ms", ascending=False).head(args.top)
        print(f"\n{kind}: {args.top} slowest single ops")
        for _, r in top.iterrows():
            print(
                f"  {r['ms']:7.3f} ms  L{r['layer']} {r['part']:9s} {r['OP CODE']:38s} cores={r['CORE COUNT']:<3.0f} {r['in0']} {r['in1']}"
            )


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Markdown tables + max-context / max-user numbers from ``capacity.py``'s jsonl (CPU only, no device).

    python capacity_report.py [capacity.jsonl] [--reserve-gib 3]

``reserve`` = DRAM kept out of the budget for what the allocation-only test cannot see: the trace region(s), persistent all-reduce buffers,
per-step intermediates (DESIGN_NOTES uses 3 GB).
"""

import argparse
import json

GIB = 1 << 30
MIB = 1 << 20


def load(path):
    rows = [json.loads(line) for line in open(path)]
    tag = {r["tag"]: r for r in rows if "tag" in r}
    return rows, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="/home/ttuser/ssinghal/qwen4_program/b5/b5-model/capacity.jsonl")
    ap.add_argument("--reserve-gib", type=float, default=3.0)
    a = ap.parse_args()
    rows, tag = load(a.path)
    total = tag["open"]["total_bytes"]
    w = tag["weights:all(40 layers + global, no mtp)"]["allocated_bytes"]
    b32 = tag["state:B32 (no qsa pools)"]["allocated_bytes"]
    gdn = tag["state:gdn x30 (fp32 state + 4 ring slots, DRAM)"]["allocated_bytes"] - w
    ple = (
        tag["state:ple ring 9 slots"]["allocated_bytes"]
        - tag["state:gdn x30 (fp32 state + 4 ring slots, DRAM)"]["allocated_bytes"]
    )
    res = b32 - tag["state:ple ring 9 slots"]["allocated_bytes"]
    qsa = {}
    for t, r in tag.items():
        if t.startswith("qsa x10 @ctx"):
            qsa[int(t.split("@ctx")[1].split()[0])] = r
    mtp_w = next(r for r in rows if r.get("event") == "mtp")["weights_dram_bytes"]
    mtp_pool = {r["ctx"]: r["dram_bytes"] for r in rows if r.get("event") == "mtp_pool"}
    units = [r for r in rows if r.get("event") == "unit"]

    print(
        f"DRAM per chip: {total / GIB:.3f} GiB ({total} B, {tag['open']['banks']} banks x {total // tag['open']['banks'] / GIB:.3f} GiB)\n"
    )
    print(
        "| stage | DRAM allocated GiB | % of 32 GiB-class total | free GiB | largest free per bank GiB |\n|---|---:|---:|---:|---:|"
    )
    order = (
        [
            "open",
            "weights:all(40 layers + global, no mtp)",
            "state:gdn x30 (fp32 state + 4 ring slots, DRAM)",
            "state:ple ring 9 slots",
            "state:residual x3",
        ]
        + [t for t in tag if t.startswith("qsa x10 @ctx")]
        + ["weights:mtp0"]
    )
    for t in order:
        r = tag[t]
        print(
            f"| {t} | {r['allocated_bytes'] / GIB:.3f} | {100 * r['allocated_bytes'] / total:.1f} % | {r['free_bytes'] / GIB:.3f} | {r['largest_free_per_bank'] / GIB:.3f} |"
        )
    print(
        "\nPer-component (allocator bytes, DRAM): weights 40L+global %.3f GiB (global %.3f, GDN layers x30 %.3f, QSA layers x10 %.3f); GDN state+ring x30 %.3f GiB; PLE ring %.1f MiB; residual x3 %.1f MiB; MTP weights %.1f MiB"
        % (
            w / GIB,
            sum(u["dram_delta_bytes"] for u in units if u["unit"] == "global") / GIB,
            sum(u["dram_delta_bytes"] for u in units if "gdn_in" in u["tensors"]) / GIB,
            sum(u["dram_delta_bytes"] for u in units if "qsa_qkvgi" in u["tensors"]) / GIB,
            gdn / GIB,
            ple / MIB,
            res / MIB,
            mtp_w / MIB,
        )
    )

    print(
        "\n| context (16 users/chip, rows = ctx+128) | QSA x10 KV+index GiB | + MTP pool GiB | total allocated GiB (no MTP / with MTP) | free GiB (no MTP / with MTP) |\n|---:|---:|---:|---:|---:|"
    )
    for ctx, r in sorted(qsa.items()):
        q = r["allocated_bytes"] - b32
        tot, totm = r["allocated_bytes"], r["allocated_bytes"] + mtp_w + mtp_pool[ctx]
        print(
            f"| {ctx} | {q / GIB:.3f} | {mtp_pool[ctx] / GIB:.3f} | {tot / GIB:.3f} / {totm / GIB:.3f} | {(total - tot) / GIB:.3f} / {(total - totm) / GIB:.3f} |"
        )

    # ---- max contexts / users -------------------------------------------------------------------------------------------
    c0, c1 = min(qsa), max(qsa)
    rows0, rows1 = c0 + 128, c1 + 128
    per_row_layer = (
        (qsa[c1]["allocated_bytes"] - qsa[c0]["allocated_bytes"]) / (rows1 - rows0)
    ) / 10  # all 16 users, one layer, one row
    fixed_layer = (
        qsa[c0]["allocated_bytes"] - b32 - 10 * per_row_layer * rows0
    )  # per-layer ring/staging remainder (x10)
    reserve = a.reserve_gib * GIB
    print(
        f"\nSlope: {per_row_layer:.1f} B per ctx row per QSA layer for 16 users ({per_row_layer / 16:.2f} B per user-token-layer); fixed {fixed_layer / 10 / MIB:.2f} MiB per layer (staging, ring)"
    )
    print(f"\nMax context, 16 users per pair-chip (reserve {a.reserve_gib:.1f} GiB):")
    print("| layers holding KV | max context tokens per user |\n|---|---:|")
    for label, layers, extra in (("10 QSA", 10, 0), ("10 QSA + MTP layer (weights + pool)", 11, mtp_w)):
        avail = total - b32 - extra - reserve - layers * fixed_layer / 10
        ctx = int(avail / (layers * per_row_layer)) - 128
        print(f"| {label} | {ctx} ({ctx / 1024:.1f}K) |")

    print(
        f"\nMax users at a given context (reserve {a.reserve_gib:.1f} GiB); GDN state/ring + PLE ring scale with users (tile-row padding ignored), weights fixed:"
    )
    gdn_per_user = gdn / 32
    ple_per_user = ple / 32
    print("| context | KV layout | layers | max users total | note |\n|---:|---|---:|---:|---|")
    for ctx in (8192, 16384, 32768):
        rows_ctx = ctx + 128
        kv_user = per_row_layer / 16 * rows_ctx  # one user, one layer
        for layout, share in (("QSA DP2xTP2 (chip holds users/2)", 0.5), ("KV duplicated (chip holds all users)", 1.0)):
            for label, layers, extra in (("10", 10, 0), ("11 (+MTP)", 11, mtp_w)):
                budget = total - w - extra - reserve - res
                per_user = gdn_per_user + ple_per_user + share * layers * kv_user
                u = int(budget / per_user)
                print(f"| {ctx} | {layout} | {label} | {u} | per-user chip bytes {per_user / MIB:.1f} MiB |")


if __name__ == "__main__":
    main()

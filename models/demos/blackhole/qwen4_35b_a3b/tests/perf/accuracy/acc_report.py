# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Markdown tables for RESULT.md from ``acc_oracle.py`` jsonl rows (``acc/layers_attr.jsonl``): the per-layer device-vs-oracle tables and the
per-family quantization attribution.

    python acc_report.py acc/layers_attr.jsonl [acc/chains_all.jsonl]
"""

import json
import sys
from collections import defaultdict


def load(path):
    rows = defaultdict(dict)  # layer -> variant -> row
    for line in open(path):
        r = json.loads(line)
        if r.get("ev") == "layer":
            rows[r["layer"]][r["variant"]] = r
    return rows


def main():
    rows = load(sys.argv[1])
    print(
        "| L | type | HC read | mixer | HC write | HC read (mlp) | MoE (own routing) | MoE (device routing) | HC write (mlp) | same top-8 | | mixer vs orig | MoE(dev routing) vs orig |"
    )
    print("|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--|--:|--:|")
    for i in sorted(rows):
        d, o = rows[i]["dev"], rows[i]["orig"]
        p = lambda k: f"{d[k][0]:.5f}"
        kind = "QSA" if d["kind"] != "linear_attention" else "GDN"
        print(
            f"| {i} | {kind} | {p('hcr_a')} | {p('mix')} | {p('hcw_a')} | {p('hcr_m')} | {p('moe')} | {p('moe_f')} | {p('hcw_m')} | {d['route_match']:.3f} | | "
            f"{o['mix'][1] * 100:.2f}% | {o['moe_f'][1] * 100:.1f}% |"
        )
    variants = [v for v in next(iter(rows.values())) if v not in ("orig", "dev")]
    print()
    print(
        "quantization attribution: relative L2 error of the oracle output vs the original-weights oracle, same device input (mixer / MoE with the device routing)"
    )
    print("| L | type | " + " | ".join(f"{v} mix | {v} moe" for v in variants) + " |")
    print("|--:|:--|" + "--:|--:|" * len(variants))
    acc = defaultdict(list)
    for i in sorted(rows):
        cells = []
        for v in variants:
            r = rows[i].get(v)
            qm, qf = (r.get("q_mix", 0.0), r.get("q_moe_f", 0.0)) if r else (float("nan"),) * 2
            acc[(v, "mix", rows[i]["dev"]["kind"] != "linear_attention")].append(qm)
            acc[(v, "moe")].append(qf)
            cells.append(f"{qm * 100:.2f}% | {qf * 100:.2f}%")
        print(
            f"| {i} | {'QSA' if rows[i]['dev']['kind'] != 'linear_attention' else 'GDN'} | " + " | ".join(cells) + " |"
        )
    print()
    print("| variant | mean mixer err GDN | mean mixer err QSA | mean MoE err |")
    print("|:--|--:|--:|--:|")
    for v in variants:
        m = lambda k: sum(acc[k]) / max(len(acc[k]), 1) * 100
        print(f"| {v} | {m((v, 'mix', False)):.2f}% | {m((v, 'mix', True)):.2f}% | {m((v, 'moe')):.2f}% |")


def chains(path):
    """Free-running chains: per layer, the residual PCC of device vs each oracle chain, and each chain's relative distance to the orig chain."""
    ch = defaultdict(dict)  # layer -> chain -> row
    for line in open(path):
        r = json.loads(line)
        if r.get("ev") == "chain":
            ch[r["layer"]][r["chain"]] = r
    names = list(next(iter(ch.values())))
    print()
    print(
        "hidden residual after each layer, free-running chains (own residual, same tokens): PCC of the DEVICE residual vs the chain, and |chain - orig chain| / |orig chain|"
    )
    print("| L | device vs orig | device vs dev | " + " | ".join(f"{n} vs orig" for n in names if n != "orig") + " |")
    print("|--:|--:|--:|" + "--:|" * (len(names) - 1))
    for i in sorted(ch):
        row = ch[i]
        cells = [f"{row[n]['rel_vs_orig_chain'] * 100:.2f}%" for n in names if n != "orig"]
        print(
            f"| {i} | {row['orig']['pcc_vs_device']:.4f} | {row['dev']['pcc_vs_device']:.4f} | "
            + " | ".join(cells)
            + " |"
        )


if __name__ == "__main__":
    main()
    if len(sys.argv) > 2:
        chains(sys.argv[2])

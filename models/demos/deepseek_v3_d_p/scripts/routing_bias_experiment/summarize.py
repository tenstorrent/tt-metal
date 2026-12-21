# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Print results.json as ASCII tables: python summarize.py [results.json]"""

import json
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
r = json.load(open(path))
print(f"main {r['main']}  ubb_layout {r['ubb_layout']}  init_helpers crosscheck {r['crosscheck_init_helpers']}")
for mk, m in r["models"].items():
    rt = m["router"]
    print(
        f"\n### {mk}: E={rt['experts']} top-k={rt['top_k']} n_group={rt['n_group']} topk_group={rt['topk_group']} "
        f"{rt['score_func']} route_scale={rt['route_scale']}"
    )
    cc = {k: v for k, v in m["crosscheck_reference_gate"].items() if isinstance(v, dict)}
    print(
        "crosscheck vs repo gate:",
        {k: (v["ref_identical_picks"], round(v["device_same_picks_pct"], 1)) for k, v in cc.items()},
        "imported",
        m["crosscheck_reference_gate"].get("imported"),
    )
    for mesh, mr in m["meshes"].items():
        cap = mr["capacity"]
        print(f"\n{mk} {mesh} (chunk {mr['chunk']}, {mr['experts_per_chip']} experts/chip, capacity {cap})")
        hdr = f"{'shape':<14}{'B used':>8}{'contain%':>10}{'chip max/mean':>15}{'max exp load/cap':>18}{'weights':>22}  verdict"
        print(hdr)
        print("-" * len(hdr))
        T = mr["chunk"]
        avg = [a for a in mr["avg"] if a["tokens"] == T]
        for kind in ("normal", "rmsnorm"):
            xs = [a for a in avg if a["kind"] == kind]
            mm = max(a["per_chip"]["max_over_mean"] for a in xs)
            um = max(a["per_ubb"]["max_over_mean"] for a in xs)
            ld = max(a["per_expert_max"] for a in xs)
            print(
                f"{'avg/' + kind:<14}{'0':>8}{'-':>10}{mm:>15.3f}{f'{ld}/{cap}':>18}{'bias-free':>22}  "
                f"{len(xs)} seeds, worst; per-UBB max/mean {um:.3f}"
            )
        for h in mr["hot_chip"] + mr["hot_ubb"]:
            c0 = [c for c in h["cases"] if c["tokens"] == T and c["kind"] == "normal"][0]
            d = c0["B_2xmin"]["device"]
            cont = min(h["containment_pct_at_B_used_min_over_cases"].values())
            spread = (
                h["per_chip_in_ubb"]["max_over_mean"] if "per_chip_in_ubb" in h else d["hot_expert_load_max_over_mean"]
            )
            w = d["weights"]
            ok = cont == 100.0 and d["load"]["per_expert_max"] <= cap
            print(
                f"{h['label']:<14}{h['B_used']:>8.3f}{cont:>10.1f}{spread:>15.3f}"
                f"{str(d['load']['per_expert_max']) + '/' + str(cap):>18}"
                f"{'sum=' + format(w['sum_mean'], '.2f') + ' max=' + format(w['max_single'], '.3f'):>22}  "
                f"{'PASS' if ok else 'FAIL'} (B*={h['B_min_max_over_cases']:.3f}, rows on chip "
                f"{d['load']['max_rows_on_a_chip']})"
            )
        print(
            "in-hot-set fidelity (token picks == router's own top-k inside the hot set, %; device / bf16), hot-chip"
            f"{mr['hot_chip'][0]['label'][8:]} normal:"
        )
        c0 = [c for c in mr["hot_chip"][0]["cases"] if c["tokens"] == T and c["kind"] == "normal"][0]
        print(
            "   "
            + "  ".join(
                f"B={k[2:]}: {c0[k]['device']['token_pick_matches_ideal_pct']:.1f}/"
                f"{c0[k]['bf16']['token_pick_matches_ideal_pct']:.1f}"
                f" (unused {c0[k]['device']['hot_experts_unused']}/{c0[k]['bf16']['hot_experts_unused']})"
                for k in c0
                if k.startswith("B_") and isinstance(c0[k], dict)
            )
        )
        print("   per-token control:", {k: v for k, v in mr["per_token_control"].items() if k != "note"})

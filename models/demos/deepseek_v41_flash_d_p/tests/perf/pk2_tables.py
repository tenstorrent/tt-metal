# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PK.2 (offline, CPU): the report's tables from test_pk2_send_exposure.py's json.

    python -m models.demos.deepseek_v41_flash_d_p.tests.perf.pk2_tables /scratch/$USER/pk2/exposure.json
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

CASES = ("1x8k", "2x4k", "4x2k", "4x1792s", "8x1k")
INHERENT = {  # per-history work (n histories of h rows): more context
    "bringup.ds41.unpack_fp8_rows": "key decodes",
    "bringup.ds41.ckv_bfp4_rows_targets": "history packs",
    "bringup.ds41.ckv_bfp4_rows": "history packs",
    "bringup.ds41.ring_indexer_score": "indexer score",
}
GROUPS = {
    "bringup.ds41.chunk_program": "chunk_program (sends + derive; rt, K-83)",
    "bringup.ds41.layer_send": "layer_send (snapshot + window sends)",
    "bringup.ds41.sparse_sdpa": "sparse_sdpa",
    "bringup.ds41.update_padded_kv_cache_targets": "served writes",
    "bringup.ds41.embedding": "glued tables (embedding)",
    "multiply": "row masks (multiply)",
    "slice": "slices",
    "bringup.ds41.pack_fp8_rows": "pack_fp8_rows",
    "bringup.ds41.high_bw_all_gather": "high_bw_all_gather",
}
MOE = ("moe_block", "grouped_matmul", "all_to_all_async_generic")


def med(xs):
    return statistics.median(xs) if xs else 0.0


def ops_med(cell: dict) -> dict:
    out = defaultdict(list)
    for p in cell.get("prof") or []:
        for op, (_, ms) in p["ops"].items():
            out[op].append(ms)
    n = len(cell.get("prof") or [])
    return {k: med(v + [0.0] * (n - len(v))) for k, v in out.items()}


def cat(name: str) -> str:
    """A named send / serial window -> its category."""
    if name.startswith("serial["):
        kind = name[7:].split(":", 1)[0]
        sends = name.split("]:", 1)[1]
        if sends == "?":
            return f"serial {kind} (no send: device idle between two stamps)"
        if kind == "finish":
            return "serial key tails (Keys.finish: this chunk's decoded key rows)"
        return f"serial {kind}: {sends.split(':')[0]}"
    if name.startswith("launch"):
        return "first-gather launch"
    kinds = sorted({p.split(":")[0] for p in name.split("+")})
    return "region: " + "+".join(kinds)


def by_send_run(x: dict, remap: bool) -> dict:
    """One stamped run's exposed ms per send name, rebuilt from its regions and serial windows. ``remap``: the first
    probe's json named a stall after the gather launched; the gather that held the column is the one before it."""
    out = defaultdict(float)
    for key, gathers, tot, comp, col, sw, blame, *_ in x["by_region"]:
        for k, v in blame.items():
            how, nm = k.split("<-", 1)
            if remap and how == "stall":
                j = gathers.index(nm) if nm in gathers else -1
                nm = gathers[j - 1] if j >= 1 else "launch(first)"
            out[nm] += v
    for row in x["serial_list"]:
        out[f"serial[{row[0]}]:{row[1]}"] += row[2]
    return out


def main(path: str) -> None:
    d = json.load(open(path))
    remap = d.get("meta", {}).get("blame") != "previous"
    cells = {k: v for k, v in d.items() if k != "meta" and "error" not in v}
    pos = sorted({int(k.split("|")[2]) for k in cells})
    kinds = ("steady", "resumed")

    print("## Table 1: exposure per cell (stamps: worst chip a run, median of runs)\n")
    print(
        "| case | kind | history | wall | rt device | exposed sends (regions + serial) | of which key tails (serial) "
        "| region switches | regions | region compute | hide off: rt device / wall delta | sends a chunk (MB a chip, est.) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for h in pos:
        for kind in kinds:
            for c in CASES:
                k = f"{c}|{kind}|{h}"
                if k not in cells:
                    continue
                v = cells[k]
                sm = v["summary"]
                kt = sum(x for n, x in sm["by_send"].items() if n.startswith("serial[finish"))
                off = d.get(f"{k}|hideoff")
                offs = "-"
                if off and "summary" in off:
                    offs = (
                        f"{off['summary']['device'] - sm['device']:+.2f} / {off['summary']['wall'] - sm['wall']:+.1f}"
                    )
                elif off:
                    offs = "error"
                rows = 0
                if v["stamped"]:
                    rows = sum(r for _, r in v["stamped"][-1]["sends"])
                mb = rows * 64 / 1e6 / 32  # (rough: 64 B a record row; spread over 32 chips)
                if remap is False and not sm["wall"]:
                    kt_pre = [
                        r[3]
                        for x in v["stamped"]
                        for r in x["serial_list"]
                        if r[0].startswith("finish") and r[3] is not None
                    ]
                    kt_snd = [
                        r[4]
                        for x in v["stamped"]
                        for r in x["serial_list"]
                        if r[0].startswith("finish") and r[4] is not None
                    ]
                    kt = f"{kt:.3f} (gap before the send {sum(kt_pre) / max(1, len(v['stamped'])):.3f}, send {sum(kt_snd) / max(1, len(v['stamped'])):.3f})"
                    print(
                        f"| {c} | {kind} | {h} | - | - | {sm['exposed']:.3f} ({sm['regions_exposed']:.3f} + {sm['serial']:.3f}) | {kt} | {sm['switch']:.3f} | {sm['n_regions']:.0f} | {sm['compute']:.2f} | - | {mb:.2f} |"
                    )
                    continue
                kt = f"{kt:.3f}"
                print(
                    f"| {c} | {kind} | {h} | {sm['wall']:.1f} | {sm['device']:.2f} | {sm['exposed']:.3f} "
                    f"({sm['regions_exposed']:.3f} + {sm['serial']:.3f}) | {kt} | {sm['switch']:.3f} | "
                    f"{sm['n_regions']:.0f} | {sm['compute']:.2f} | {offs} | {mb:.2f} |"
                )

    print("\n## Table 2: every exposed ms by category (median over stamped runs, worst chip)\n")
    allcat = set()
    rows = {}
    for k, v in cells.items():
        per = defaultdict(list)
        for x in v["stamped"]:
            acc = defaultdict(float)
            for n, ms in by_send_run(x, remap).items():
                acc[cat(n)] += ms
            acc["region switches (load + clear)"] = x["switch"]
            for c_, ms in acc.items():
                per[c_].append(ms)
        rows[k] = {c_: med(xs + [0.0] * (len(v["stamped"]) - len(xs))) for c_, xs in per.items()}
        allcat |= set(rows[k])
    cats = sorted(allcat)
    print("| case | kind | history | " + " | ".join(cats) + " |")
    print("|---|---|---|" + "---|" * len(cats))
    for h in pos:
        for kind in kinds:
            for c in CASES:
                k = f"{c}|{kind}|{h}"
                if k in rows:
                    print(f"| {c} | {kind} | {h} | " + " | ".join(f"{rows[k].get(x, 0.0):.3f}" for x in cats) + " |")

    print(
        "\n## Table 3: per region (the last stamped run; key, gathers, exposed, compute, gather-column span, switch)\n"
    )
    for h in pos:
        for c in ("2x4k", "8x1k"):
            k = f"{c}|steady|{h}"
            if k in cells and cells[k]["stamped"]:
                x = cells[k]["stamped"][-1]
                print(
                    f"- {k}: "
                    + "; ".join(
                        f"{r[0]} {r[1]} exp {r[2]:.3f} comp {r[3]:.2f} col {r[4]:.2f} sw {r[5]:.3f}"
                        for r in x["by_region"]
                    )
                )
                print(f"  serial: {x['serial_list']}")

    print("\n## Table 4: per-segment overhead over 1x8k (rt device, slowest chip, median of runs; ms)\n")
    for h in pos:
        for kind in kinds:
            base = cells.get(f"1x8k|{kind}|{h}")
            if base is None:
                continue
            ob = ops_med(base)
            print(f"\n### {kind}, {h}\n")
            print("| item | kind | " + " | ".join(c for c in CASES[1:]) + " |")
            print("|---|---|" + "---|" * (len(CASES) - 1))
            lines = defaultdict(dict)
            for c in CASES[1:]:
                v = cells.get(f"{c}|{kind}|{h}")
                if v is None:
                    continue
                oc = ops_med(v)
                tot = v["summary"]["device"] - base["summary"]["device"]
                lines[("rt device, total", "")][c] = tot
                lines[("wall", "")][c] = v["summary"]["wall"] - base["summary"]["wall"]
                lines[("host enqueue", "")][c] = v["summary"]["host"] - base["summary"]["host"]
                lines[("ttnn calls a chunk", "launches")][c] = v["summary"]["ncalls"] - base["summary"]["ncalls"]
                acc = defaultdict(float)
                seen = set()
                for op in set(ob) | set(oc):
                    dlt = oc.get(op, 0.0) - ob.get(op, 0.0)
                    if op in INHERENT:
                        acc[(INHERENT[op], "inherent")] += dlt
                    elif op in GROUPS:
                        acc[(GROUPS[op], "see text")] += dlt
                    elif any(m in op for m in MOE):
                        acc[("MoE (not touched)", "-")] += dlt
                    else:
                        acc[("every other op", "-")] += dlt
                    seen.add(op)
                for kk, vv in acc.items():
                    lines[kk][c] = vv
                lines[("exposed sends (stamps)", "fixable")][c] = v["summary"]["exposed"] - base["summary"]["exposed"]
                lines[("region switches (stamps)", "fixable")][c] = v["summary"]["switch"] - base["summary"]["switch"]
            for (item, kd), vals in sorted(lines.items(), key=lambda x: x[0][0]):
                print(f"| {item} | {kd} | " + " | ".join(f"{vals.get(c, 0.0):+.2f}" for c in CASES[1:]) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/scratch/dnijemcevic/pk2/exposure.json")

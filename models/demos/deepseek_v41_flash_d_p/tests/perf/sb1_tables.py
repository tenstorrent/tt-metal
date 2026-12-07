# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SB.1 tables (offline, no device): stall rate and walls per variant from tests/perf/test_sb1_stall.py's raw records.

A b2b run is a stall run when its per-chunk wall is above the cell's lower quartile + 5 ms (MS.1, ladder_common
.stall_rate); a sync chunk when its own wall is. The cell's quartile is pooled over every variant of the cell (one
reference for all), and also per variant (the ladder's own definition). Paired: each round's variant - def.

    python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/sb1_tables.py /scratch/$USER/sb1/sb1.json.gz
"""

from __future__ import annotations

import gzip
import json
import sys

import numpy as np

STALL_MS = 5.0


def _rate(x, lo):
    x = np.asarray(x, float)
    return float((x > lo + STALL_MS).mean()) if len(x) else float("nan")


def tables(path: str) -> str:
    d = json.load(gzip.open(path, "rt"))
    meta = d["meta"]
    variants, modes = list(meta["variants"]), meta["modes"]
    out = [
        f"head {meta['head']}, b2b_n {meta['b2b_n']}, rounds {meta['rounds']}, foreign busy CPUs "
        f"{meta.get('busy_foreign_cpus')}"
    ]
    pooled = {(v, m): [0, 0] for v in variants for m in modes}
    for key, cell in d.items():
        if key == "meta" or not isinstance(cell, dict) or "runs" not in cell:
            continue
        runs = cell["runs"]
        out.append(f"\n### {key} (builds {cell['builds']})\n")
        out.append(
            "| variant | mode | median ms a chunk (IQR) | stall rate pooled q25 | stall rate own q25 | "
            "paired vs def (median [IQR]) | faster than def |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for m in modes:

            def vals(v):
                rs = [r for r in runs if r["variant"] == v and r["mode"] == m]
                if m == "sync":
                    return rs, [c for r in rs for c in r["chunks"]]
                return rs, [r["per_chunk"] for r in rs]

            allv = [x for v in variants for x in vals(v)[1]]
            lo = np.percentile(allv, 25)
            base = {r["round"]: r["per_chunk"] for r in vals("def")[0]}
            for v in variants:
                rs, x = vals(v)
                own = np.percentile(x, 25)
                pr = _rate(x, lo)
                pooled[(v, m)][0] += pr * len(x)
                pooled[(v, m)][1] += len(x)
                q1, q2, q3 = np.percentile(x, [25, 50, 75])
                if v == "def":
                    pair, fast = "-", "-"
                else:
                    dd = np.array([r["per_chunk"] - base[r["round"]] for r in rs if r["round"] in base])
                    a, b, c = np.percentile(dd, [25, 50, 75])
                    pair, fast = f"{b:+.2f} [{a:+.2f}, {c:+.2f}]", f"{int((dd < 0).sum())}/{len(dd)}"
                out.append(
                    f"| {v} | {m} | {q2:.2f} ({q1:.2f}-{q3:.2f}) | {100 * pr:.1f} % | "
                    f"{100 * _rate(x, own):.1f} % | {pair} | {fast} |"
                )
    out.append("\n### pooled over cells (pooled-q25 stall rate)\n")
    out.append("| variant | " + " | ".join(modes) + " |")
    out.append("|---|" + "---|" * len(modes))
    for v in variants:
        out.append(
            f"| {v} | "
            + " | ".join(
                f"{100 * pooled[(v, m)][0] / max(1, pooled[(v, m)][1]):.1f} % ({pooled[(v, m)][1]})" for m in modes
            )
            + " |"
        )
    # box state
    allr = [r for k, c in d.items() if k != "meta" and isinstance(c, dict) for r in c.get("runs", [])]
    if allr:
        av = [r["box0"]["avail"] for r in allr]
        sw = [r["box0"]["swap_used"] for r in allr]
        un = [r["box0"]["unacc"] for r in allr]
        psi = lambda k: sum(r["psi"].get(k, 0) for r in allr)  # noqa: E731
        vm = lambda k: sum(r["vm"].get(k, 0) for r in allr)  # noqa: E731
        out.append(
            f"\nbox over {len(allr)} runs: MemAvailable {min(av):.1f}-{max(av):.1f} GiB, swap used {min(sw):.2f}-"
            f"{max(sw):.2f} GiB, unaccounted {min(un):.1f}-{max(un):.1f} GiB; PSI totals in runs (us): memory some "
            f"{psi('memory_some')} full {psi('memory_full')}, cpu some {psi('cpu_some')}, io some {psi('io_some')}; "
            f"swap-ins {vm('pswpin')}, swap-outs {vm('pswpout')}, major faults {vm('pgmajfault')}, compact stalls "
            f"{vm('compact_stall')}"
        )
        st = [r for r in allr if r["psi"].get("memory_some", 0) > 0 or r["vm"].get("pswpin", 0) > 0]
        out.append(f"runs with memory PSI or swap-ins: {len(st)}")
        # stall vs memory pressure: a run stalls when its per-chunk wall (b2b) / its slowest chunk (sync) is above the
        # cell-mode's pooled q25 + 5 ms
        out.append("\n### stall runs vs the run's memory pressure (pooled q25 per cell and mode)\n")
        out.append(
            "| mode | runs with memory PSI > 0: stall rate | runs without: stall rate | memory PSI us a stall "
            "run (median) | a clean run (median) | swap-ins a stall run (mean) | a clean run (mean) |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for m in modes:
            flag, psis, sws = [], [], []
            for key, cell in d.items():
                if key == "meta" or not isinstance(cell, dict) or "runs" not in cell:
                    continue
                rs = [r for r in cell["runs"] if r["mode"] == m]
                if not rs:
                    continue
                v = [max(r["chunks"]) if m == "sync" else r["per_chunk"] for r in rs]
                allc = [c for r in rs for c in r["chunks"]] if m == "sync" else v
                lo = np.percentile(allc, 25)
                for r, x in zip(rs, v):
                    flag.append(x > lo + STALL_MS)
                    psis.append(r["psi"].get("memory_some", 0))
                    sws.append(r["vm"].get("pswpin", 0))
            flag, psis, sws = np.array(flag), np.array(psis), np.array(sws)
            if not len(flag):
                continue
            hp = psis > 0
            out.append(
                f"| {m} | {100 * flag[hp].mean() if hp.any() else float('nan'):.1f} % ({hp.sum()}) | "
                f"{100 * flag[~hp].mean() if (~hp).any() else float('nan'):.1f} % ({(~hp).sum()}) | "
                f"{np.median(psis[flag]) if flag.any() else 0:.0f} | {np.median(psis[~flag]):.0f} | "
                f"{sws[flag].mean() if flag.any() else 0:.1f} | {sws[~flag].mean():.1f} |"
            )
    return "\n".join(out)


if __name__ == "__main__":
    print(tables(sys.argv[1]))

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WD.2 (host only): WD.1's two report tables (section 1: the wall split; section 2: the non-MoE per-op rows) for the
cells of a test_wd1_chunk_time.py record, each beside the same cell of a WD.1 record (column "WD.1").

Section 1's columns are WD.1's (results/WD.1_report.md section 1), from wd1_tables.split:
- every interval's idle (stamped elapsed - rt busy) clipped at 0; over-booked = the sum of the negative ones (rt busy
  above the stamped elapsed, K-83);
- prologue = idle of the prologue + embed intervals; L0 / L1 / L2 = idle of their interval;
- L3-L20 = the idles of layers 3-20 (L20 -> end included); of it L8 + L14;
- clock deficit = (end stamp -> sync return) - 0.17 (the idle-mesh stamp + sync, test_wd1_sync_probe);
- rest = exposed - (prologue + L0 + L1 + L2 + L3-L20 + deficit + 0.17) + over-booked;
- eff. GHz = the stamp ticks begin -> end over (instrumented wall - 0.17 - the begin stamp's host time): the ladder's
  chip / the median chip / the slowest chip (medians over the instrumented runs).
A cell key "<case>|<kind>|<history>[|serving]" is matched to the WD.1 key without the "|serving" suffix.

    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd2_tables <wd2.json.gz> <wd1.json.gz> \\
        [<more records of the same cells: their profiled runs join the per-op medians>]
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict

from models.demos.deepseek_v41_flash_d_p.tests.perf import wd1_tables as T

SYNC = 0.17
MOE = {"experts", "router", "shared_expert", "moe_add"}


def split_row(cell: dict, ghz: float) -> dict:
    s = T.split(cell, ghz)
    raw = {r["iv"]: r["idle"] for r in s["rows"]}
    over = -sum(min(0.0, v) for v in raw.values())
    iv = {k: max(0.0, v) for k, v in raw.items()}
    l3 = sum(iv.get(f"L{k}", 0.0) for k in range(3, 21))
    l814 = iv.get("L8", 0.0) + iv.get("L14", 0.0)
    pro = iv.get("prologue", 0.0) + iv.get("embed", 0.0)
    deficit = s["end"] - SYNC
    exposed = s["plain"] - s["ladder"]
    rest = exposed - (pro + iv["L0"] + iv["L1"] + iv["L2"] + l3 + deficit + SYNC) + over
    names = [x[0] for x in cell["inst"][0]["stamps"]]
    b, e = names.index("begin"), names.index("end")
    eff = []
    for run in cell["inst"]:
        t = [c[e] - c[b] for c in run["clk"]]
        w = (run["wall"] - SYNC - run["stamps"][b][1]) * 1e6
        eff.append((t[s["crit"]] / w, statistics.median(t) / w, min(t) / w))
    effm = [statistics.median(v[i] for v in eff) for i in range(3)]
    return dict(
        wall=s["plain"],
        device=s["ladder"],
        exposed=exposed,
        prologue=pro,
        L0=iv["L0"],
        L1=iv["L1"],
        L2=iv["L2"],
        L3_20=l3,
        L8_14=l814,
        deficit=deficit,
        sync=SYNC,
        over=over,
        rest=rest,
        host=s["plain_host"],
        lag=s["lag_end"],
        eff=effm,
        builds=s["builds"],
        inst=s["inst"],
    )


COLS = [
    ("wall", "wall"),
    ("device", "device"),
    ("exposed", "exposed"),
    ("prologue", "prologue"),
    ("L0", "L0"),
    ("L1", "L1"),
    ("L2", "L2"),
    ("L3_20", "L3-L20"),
    ("L8_14", "of it L8 + L14"),
    ("deficit", "clock deficit"),
    ("sync", "sync"),
    ("over", "over-booked"),
    ("rest", "rest"),
    ("host", "host enqueue"),
    ("lag", "lag at end"),
]


def _fmt(k, v):
    if k == "rest":
        return f"{v:+.2f}"
    return f"{v:.1f}" if k in ("wall", "device", "exposed", "host", "lag") else f"{v:.2f}"


def print_split(d2: dict, d1: dict) -> None:
    print("| cell | run | " + " | ".join(h for _, h in COLS) + " | eff. GHz | builds |")
    print("|---|---|" + "---|" * (len(COLS) + 2))
    for key, cell in d2.items():
        if key == "meta" or not isinstance(cell, dict) or "inst" not in cell:
            continue
        base = key.replace("|serving", "")
        rows = [("WD.2", split_row(cell, d2["meta"]["ghz"]))]
        if base in d1:
            rows.append(("WD.1", split_row(d1[base], d1["meta"]["ghz"])))
        for tag, r in rows:
            vals = " | ".join(_fmt(k, r[k]) for k, _ in COLS)
            g = " / ".join(f"{x:.3f}" for x in r["eff"])
            print(f"| {key.replace('|', ' ')} | {tag} | {vals} | {g} | {r['builds']} |")


def _shape(sh: str) -> str:
    """The per-target row ops' leading target count (24 in WD.1's records, 12 now) as N, so the rows match."""
    return re.sub(r"(^|· )\d+x1x", r"\1Nx1x", sh)


def ops_by_key(cells: list) -> dict:
    """(phase, op, shape) -> (calls, ms, cores): the median ms over every profiled run of ``cells`` (the same cell
    from one or more records)."""
    runs = []
    for cell in cells:
        for i in range(len(cell.get("prof") or [])):
            one = defaultdict(lambda: [0, 0.0, 0])
            for ph, op, shape, calls, ms, cores, progs in T.ops(cell, i):
                g = one[(ph, op, _shape(shape))]
                g[0] += calls
                g[1] += ms
                g[2] = max(g[2], cores)
            runs.append(one)
    out = {}
    for k in set().union(*runs) if runs else ():
        got = [r[k] for r in runs if k in r]
        ms = statistics.median([g[1] for g in got] + [0.0] * (len(runs) - len(got)))
        out[k] = (max(g[0] for g in got), ms, max(g[2] for g in got))
    return out


def phases(o: dict) -> dict:
    acc = defaultdict(float)
    for (ph, _, _), (_, ms, _) in o.items():
        acc[ph] += ms
    return dict(sorted(acc.items(), key=lambda kv: -kv[1]))


def print_ops(d2: dict, d1: dict, key: str, min_ms: float = 0.04, extra: tuple = ()) -> None:
    o2 = ops_by_key([d2[key]] + [x[key] for x in extra if key in x])
    base = key.replace("|serving", "")
    o1 = ops_by_key([d1[base]]) if base in d1 else {}
    p2, p1 = phases(o2), phases(o1)
    n = len(d2[key]["prof"]) + sum(len(x[key]["prof"]) for x in extra if key in x)
    print(f"\n### {key} (median of {n} profiled runs)\n\nsections (ms a chunk, WD.2 / WD.1):")
    print(", ".join(f"{k} {v:.2f} / {p1.get(k, 0.0):.2f}" for k, v in p2.items()))
    print(
        "\n| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted(set(o2) | set(o1), key=lambda k: -(o2.get(k, (0, 0.0, 0))[1]))
    for k in keys:
        if k[0] in MOE:
            continue
        c2, m2, x2 = o2.get(k, (0, 0.0, 0))
        c1, m1, x1 = o1.get(k, (0, 0.0, 0))
        if max(m1, m2) < min_ms:
            continue
        u2 = f"{m2 / c2 * 1e3:.0f}" if c2 else "-"
        u1 = f"{m1 / c1 * 1e3:.0f}" if c1 else "-"
        print(f"| {k[0]} | {k[1]} | {k[2]} | {c2} | {m2:.3f} | {u2} | {x2} | {m1:.3f} | {u1} | {x1} |")


def main(argv):
    d2, d1 = T.load(argv[0]), T.load(argv[1])
    extra = tuple(T.load(p) for p in argv[2:])
    print_split(d2, d1)
    for key, cell in d2.items():
        if key != "meta" and isinstance(cell, dict) and cell.get("prof"):
            print_ops(d2, d1, key, extra=extra)


if __name__ == "__main__":
    main(sys.argv[1:])

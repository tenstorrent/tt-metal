# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WR.1 analysis of tests/perf/test_hw3_stall.py's raw records with HW3_VARIANTS=rpoff,rpon (host only).

Per cell: the per-chunk wall medians of each side (every level, and chunk level alone), the paired per-round
rpon - rpoff (median, mean, a 95 % bootstrap CI of the mean, rounds on faster), the stall rate (runs > the cell's
q25 + 5 ms), and the runqueue wait a run of the threads the switch moves (schedstat, rpon's moves; the same tids on
rpoff). Pooled: the paired relative difference over every cell.

    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/wr1_tables.py /scratch/$USER/wr1/wr1a.json.gz
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from collections import defaultdict


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2] if s else float("nan")


def q(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))] if s else float("nan")


def ci(xs, n=4000, seed=5):
    if not xs:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main(out):
    with gzip.open(out, "rt") as f:
        rep = json.load(f)
    pooled, stall_all = [], defaultdict(list)
    rows = []
    for key, v in rep.items():
        if key == "meta":
            continue
        with gzip.open(v["file"], "rt") as f:
            d = json.load(f)
        runs = d["runs"]
        moved = set()
        for r in runs:
            moved |= set((r.get("repin") or {}).get("moves", {}))
        by = defaultdict(dict)
        for r in runs:
            by[(r["round"], r["level"])][r["variant"]] = r
        side = {s: [r["per_chunk"] for r in runs if r["variant"] == s] for s in ("rpoff", "rpon")}
        sidec = {s: [r["per_chunk"] for r in runs if r["variant"] == s and r["level"] == "chunk"] for s in side}
        pr, prc, rel = [], [], []
        for (rd, lv), x in sorted(by.items()):
            if "rpoff" in x and "rpon" in x:
                dd = x["rpon"]["per_chunk"] - x["rpoff"]["per_chunk"]
                pr.append(dd)
                rel.append(dd / x["rpoff"]["per_chunk"])
                if lv == "chunk":
                    prc.append(dd)
        pooled += rel
        q25 = q(side["rpoff"] + side["rpon"], 0.25)
        st = {s: sum(x > q25 + 5 for x in side[s]) / max(1, len(side[s])) for s in side}
        for s in side:
            stall_all[s] += [x > q25 + 5 for x in side[s]]
        wait = {s: [] for s in side}
        for r in runs:
            sch = r.get("sched", {})
            wait[r["variant"]].append(sum(sch.get(t, (0, 0))[1] for t in moved) / 1e6)
        lo, hi = ci(pr)
        rows.append(key)
        print(
            f"{key:24s} builds {d['builds']:2d} | median rpoff {med(side['rpoff']):7.2f} rpon {med(side['rpon']):7.2f}"
            f" (chunk level {med(sidec['rpoff']):7.2f} / {med(sidec['rpon']):7.2f}) ms a chunk | paired on-off median"
            f" {med(pr):+.2f} mean {sum(pr) / max(1, len(pr)):+.2f} [{lo:+.2f}, {hi:+.2f}] faster"
            f" {sum(x < 0 for x in pr)}/{len(pr)} (chunk level median {med(prc):+.2f}) | stall {100 * st['rpoff']:.0f} ->"
            f" {100 * st['rpon']:.0f} % | moved threads' rq wait a run {med(wait['rpoff']):.1f} -> {med(wait['rpon']):.1f} ms"
        )
    lo, hi = ci(pooled)
    print(
        f"pooled: paired rel median {100 * med(pooled):+.2f} % mean {100 * sum(pooled) / max(1, len(pooled)):+.2f} %"
        f" [{100 * lo:+.2f}, {100 * hi:+.2f}] faster {sum(x < 0 for x in pooled)}/{len(pooled)};"
        f" stall {100 * sum(stall_all['rpoff']) / max(1, len(stall_all['rpoff'])):.1f} ->"
        f" {100 * sum(stall_all['rpon']) / max(1, len(stall_all['rpon'])):.1f} %"
    )
    print("moves (rpon):", rep["meta"].get("moves"), "contended:", rep["meta"].get("contended"))


if __name__ == "__main__":
    main(sys.argv[1])

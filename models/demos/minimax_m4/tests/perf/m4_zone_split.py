# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Wall vs device split of one M4 prefill chunk: joins a wall-mode summary.json (per-zone synced wall, chunk walls)
with a tracy-mode ops CSV of the same (chunk, ISL) (per-zone DEVICE KERNEL DURATION, max over the 8 chips).

    python3 m4_zone_split.py --wall <wall summary.json> --isl 32768 --csv <ops_perf_results.csv> [--md out.md]

Per zone (summed over layers): synced wall = host work + device time with nothing overlapping; device = kernel time;
host = synced wall - device (dispatch, torch, uploads, D2H, op-to-op gaps inside the zone).
"""

import argparse
import json
import sys
from collections import defaultdict

from models.demos.common.prefill.profiling.parse_zone_perf import parse_csv, summarize
from models.demos.minimax_m4.tt.profiling import SPEC


def _leafkey(path):
    parts = path.split("/")
    if parts and parts[0] == SPEC.root_zone:
        parts = parts[1:]
    if not parts:
        return None, None
    cls = None
    if parts[0].startswith("layer"):
        cls = parts[0].split("_", 1)[1]
        parts = parts[1:]
    return cls, "/".join(parts) or "(layer)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", required=True)
    ap.add_argument("--isl", type=int, required=True)
    ap.add_argument("--csv")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    w = json.load(open(a.wall))
    pt = next(p for p in w["points"] if p["isl"] == a.isl)
    wall = defaultdict(float)
    for path, ms in pt["sections_ms"].items():
        cls, key = _leafkey(path)
        if key:
            wall[(cls, key)] += ms
    dev = defaultdict(float)
    dev_total = None
    if a.csv:
        acc, _ = parse_csv(a.csv, SPEC)
        summ = summarize(acc)
        for path, s in summ.items():
            if path == SPEC.root_zone:
                dev_total = s["ms_max"]
                continue
            cls, key = _leafkey(path)
            if key:
                dev[(cls, key)] += s["ms_max"]
    C = w["chunk"]
    lines = [
        f"## M4 chunk split: C={C}, ISL {a.isl} (chunk {pt['chunk_idx']}, prefix bucket {pt['bucket_slabs']} "
        f"slabs), {w['layers']} layers, one 8-chip stage",
        "",
        f"- chunk wall, ack sink (serving): **{pt['wall_ack_ms']} ms** = {C / pt['wall_ack_ms'] * 1e3:.0f} tok/s",
        f"- chunk wall, no per-layer ack sync: {pt['wall_noack_ms']} ms",
        f"- chunk wall with a sync around every zone: {pt['wall_section_synced_ms']} ms",
    ]
    if dev_total is not None:
        lines.append(
            f"- device kernel time, whole chunk (max chip): **{dev_total:.1f} ms** -> device roofline "
            f"{C / dev_total * 1e3:.0f} tok/s; wall/device = {pt['wall_ack_ms'] / dev_total:.1f}x"
        )
    lines += [
        "",
        "| class | zone | synced wall ms | device ms | host ms (wall-dev) | share of synced wall |",
        "|---|---|---|---|---|---|",
    ]
    keys = sorted(set(wall) | set(dev), key=lambda ck: (str(ck[0]), ck[1]))
    for ck in keys:
        wv, dv = wall.get(ck, 0.0), dev.get(ck)
        lines.append(
            f"| {ck[0] or '-'} | {ck[1]} | {wv:.1f} | {'' if dv is None else f'{dv:.1f}'} | "
            f"{'' if dv is None else f'{wv - dv:.1f}'} | {wv / pt['wall_section_synced_ms'] * 100:.1f}% |"
        )
    out = "\n".join(lines)
    print(out)
    if a.md:
        open(a.md, "w").write(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

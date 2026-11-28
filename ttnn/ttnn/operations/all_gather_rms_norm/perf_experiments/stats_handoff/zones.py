# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-chip zone timeline (start / end in us from the chip's first kernel start), robust to stray timestamps:
for every zone, the min / median / max of the per-core start and end over spans that lie inside [0, 200] us.

Usage: python zones.py [csv] [zone-substring ...]
"""

import collections
import csv
import statistics
import sys

OP_ZONES = {"ps_bulk", "rd_x", "wr_own", "ps_fence_wait"}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
    filt = sys.argv[2:]
    with open(path) as f:
        first = f.readline()
        freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = list(csv.DictReader((line.replace(", ", ",") for line in f)))
    by_dev = collections.defaultdict(list)
    for r in rows:
        by_dev[r["PCIe slot"]].append(r)
    for dev, rs in sorted(by_dev.items()):
        runs = sorted({r["run host ID"] for r in rs if r["zone name"] in OP_ZONES}, key=int)
        if not runs:
            continue
        rr = [r for r in rs if r["run host ID"] == runs[-1]]
        ks = sorted(int(r["time[cycles since reset]"]) for r in rr if r["zone name"].endswith("-KERNEL"))
        t0 = ks[len(ks) // 10]  # robust: 10th percentile of kernel zone stamps ~ the kernel start
        t0 = min(k for k in ks if k >= t0 - int(5 * freq))
        starts, spans = {}, collections.defaultdict(list)
        for r in rr:
            key = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
            t = int(r["time[cycles since reset]"])
            if r["type"] == "ZONE_START":
                starts[key] = t
            elif r["type"] == "ZONE_END" and key in starts:
                s, e = (starts.pop(key) - t0) / freq, (t - t0) / freq
                if 0 <= s <= 200 and 0 <= e <= 200:
                    spans[r["zone name"]].append((s, e))
        print(f"=== chip {dev}")
        for name, sp in sorted(spans.items(), key=lambda kv: statistics.median(s for s, _ in kv[1])):
            if name.endswith("-FW") or name.endswith("-KERNEL") or (filt and not any(x in name for x in filt)):
                continue
            ss, es = [s for s, _ in sp], [e for _, e in sp]
            print(
                f"  {name:16s} n={len(sp):3d} start min/med/max {min(ss):6.2f} {statistics.median(ss):6.2f} "
                f"{max(ss):6.2f}   end {min(es):6.2f} {statistics.median(es):6.2f} {max(es):6.2f}"
            )


if __name__ == "__main__":
    main()

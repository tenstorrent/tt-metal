# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-chip stage breakdown of all_gather_rms_norm from a device-profiler log (the AGR-* MaybeDeviceZoneScope zones).

    AGRMS_ZONES=1 scripts/run_safe_pytest.sh --profile --no-py-zones \\
        tests/ttnn/unit_tests/operations/all_gather_rms_norm/test_all_gather_rms_norm.py -k 640x1408
    python3 tests/ttnn/unit_tests/operations/all_gather_rms_norm/zone_breakdown.py [profile_log_device.csv] [--run N]

For the last program on every chip (or run host ID N): the kernel span (first kernel start to last kernel end over
all cores) and, per zone, start / end offsets from the span start (min / median / max over the cores that ran it, in
us at the logged AICLK).
"""

import csv
import statistics as st
import sys
from collections import defaultdict


def main():
    path = "generated/profiler/.logs/profile_log_device.csv"
    run = None
    args = sys.argv[1:]
    if args and not args[0].startswith("--"):
        path = args.pop(0)
    if args[:1] == ["--run"]:
        run = int(args[1])
    with open(path) as f:
        head = f.readline()
        mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = list(csv.DictReader(f, skipinitialspace=True))
    # (chip, run) -> events
    by = defaultdict(list)
    for r in rows:
        by[(int(r["PCIe slot"]), int(r["run host ID"]))].append(r)
    chips = sorted({c for c, _ in by})
    for chip in chips:
        runs = sorted(rid for c, rid in by if c == chip)
        rid = run if run is not None else runs[-1]
        ev = by[(chip, rid)]
        open_ = {}
        spans = defaultdict(list)  # zone -> [(start, end, core)]
        for r in ev:
            key = (r["core_x"], r["core_y"], r["RISC processor type"], r["zone name"])
            t = int(r["time[cycles since reset]"])
            if r["type"] == "ZONE_START":
                open_[key] = t
            elif r["type"] == "ZONE_END" and key in open_:
                spans[r["zone name"]].append((open_.pop(key), t, (r["core_x"], r["core_y"], r["RISC processor type"])))
        kern = [s for z, v in spans.items() if z.endswith("-KERNEL") for s in v]
        if not kern:
            continue
        t0 = min(s for s, _, _ in kern)
        t1 = max(e for _, e, _ in kern)
        print(f"chip {chip} run {rid}: kernel span {(t1 - t0) / mhz:.2f} us")
        us = lambda c: (c - t0) / mhz
        for z in sorted(spans, key=lambda z: st.median(s for s, _, _ in spans[z])):
            if not (z.startswith("AGR") or z.endswith("-KERNEL")):
                continue
            v = spans[z]
            starts = [us(s) for s, _, _ in v]
            ends = [us(e) for _, e, _ in v]
            durs = [(e - s) / mhz for s, e, _ in v]
            print(
                f"  {z:22s} n={len(v):4d}  start {min(starts):7.2f}/{st.median(starts):7.2f}/{max(starts):7.2f}"
                f"  end {min(ends):7.2f}/{st.median(ends):7.2f}/{max(ends):7.2f}  dur med {st.median(durs):7.2f} max {max(durs):7.2f}"
            )


if __name__ == "__main__":
    main()

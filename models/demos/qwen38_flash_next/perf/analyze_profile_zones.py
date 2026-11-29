# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where a fused program spends its time: the named zones (DeviceZoneScopedN) inside its kernels, from the device
profiler's log (generated/profiler/.logs/profile_log_device.csv of a Tracy device-profile run, e.g.
tests/test_profile_boundary.py).

The fused hyper-connection programs (tt/fused/hc_read.py, kernels/hc_read/*) mark their phases: "A-read-wdi" (the
W_di weight fetch), "dsum-group" (a di group sum), "V2-read-wup" (the merged read's W_up fetch), and so on. The ops
report only gives each program's total; this splits it. Per zone and program run (the log's run host ID): the zone's
duration on every core and RISC that ran it, the slowest of them (the program waits for its slowest core), then over
the runs the median and the max.

  python models/demos/qwen38_flash_next/perf/analyze_profile_zones.py generated/profiler/.logs/profile_log_device.csv
      [--match A-] [--all]

--match keeps zones whose name contains the text; without --all the firmware / kernel-wide zones (*-FW, *-KERNEL) are
left out, so only the kernels' own phases remain. Prints a markdown table.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

KEY = ["PCIe slot", "core_x", "core_y", "RISC processor type", "run host ID", "zone name"]
WHOLE_PROGRAM_ZONE = re.compile(r"-(FW|KERNEL)$")


def read_log(path):
    """The log -> (DataFrame of zone start / end rows, chip clock MHz). The first line holds the clock."""
    path = Path(path)
    if path.is_dir():
        path = path / "profile_log_device.csv"
    with open(path) as f:
        header = f.readline()
    match = re.search(r"CHIP_FREQ\[MHz\]:\s*(\d+)", header)
    if not match:
        raise ValueError(f"{path}: no CHIP_FREQ in the first line {header!r}")
    frame = pd.read_csv(path, skiprows=1, skipinitialspace=True)
    frame.columns = [c.strip() for c in frame.columns]
    frame = frame[frame["type"].isin(["ZONE_START", "ZONE_END"])]
    return frame, int(match.group(1))


UNPAIRED_START, UNPAIRED_END = "start without end", "end without start"


def zone_durations(frame, mhz):
    """-> (durations, unpaired). durations: one row per zone instance, KEY + duration_us. Per KEY the events are
    walked in time order and each end closes the start open before it (a zone that runs several times inside one
    program run pairs each start with its own end). A record the profiler dropped leaves an event without its partner:
    a start followed by another start, or still open at the end, and an end with no open start. Those are not paired
    with a later event (that would invent a duration) but returned in unpaired: KEY + "problem" (UNPAIRED_START /
    UNPAIRED_END) + the event's cycles."""
    frame = frame.sort_values("time[cycles since reset]", kind="stable")
    rows, unpaired = [], []
    for key, group in frame.groupby(KEY, sort=False):
        open_start = None
        for kind, cycles in zip(group["type"], group["time[cycles since reset]"]):
            if kind == "ZONE_START":
                if open_start is not None:
                    unpaired.append((*key, UNPAIRED_START, open_start))
                open_start = cycles
            elif open_start is None:
                unpaired.append((*key, UNPAIRED_END, cycles))
            else:
                rows.append((*key, (cycles - open_start) / mhz))
                open_start = None
        if open_start is not None:
            unpaired.append((*key, UNPAIRED_START, open_start))
    return (
        pd.DataFrame(rows, columns=KEY + ["duration_us"]),
        pd.DataFrame(unpaired, columns=KEY + ["problem", "cycles"]),
    )


def warn_unpaired(unpaired, match=None, out=None):
    """A warning per zone name with events left unpaired (zone_durations), so a summary over incomplete records is not
    taken at face value. -> the number of such events (after match)."""
    out = sys.stderr if out is None else out
    if match:
        unpaired = unpaired[unpaired["zone name"].str.contains(match, regex=False)]
    for (zone, problem), group in unpaired.groupby(["zone name", "problem"]):
        print(f"WARNING: zone {zone}: {len(group)} {problem} (profiler records missing; left out)", file=out)
    return len(unpaired)


def summarize(durations, match=None, include_whole_program=False):
    """Per zone name: runs, median and max over the runs of the slowest instance per run (us)."""
    d = durations
    if match:
        d = d[d["zone name"].str.contains(match, regex=False)]
    if not include_whole_program:
        d = d[~d["zone name"].str.contains(WHOLE_PROGRAM_ZONE)]
    slowest = d.groupby(["zone name", "run host ID"])["duration_us"].max().reset_index()
    table = slowest.groupby("zone name")["duration_us"].agg(runs="count", median_us="median", max_us="max")
    return table.sort_values("median_us", ascending=False).reset_index()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", help="profile_log_device.csv or the directory that holds it")
    p.add_argument("--match", help="keep zones whose name contains this text")
    p.add_argument("--all", action="store_true", help="also the firmware / whole-kernel zones (*-FW, *-KERNEL)")
    a = p.parse_args(argv)
    frame, mhz = read_log(a.log)
    durations, unpaired = zone_durations(frame, mhz)
    warn_unpaired(unpaired, a.match)
    table = summarize(durations, a.match, a.all)
    print(f"zones of {a.log} ({mhz} MHz): slowest core per program run, then median / max over runs (us)\n")
    print("| zone | runs | median us | max us |\n|---|---|---|---|")
    for row in table.itertuples(index=False):
        print(f"| {row[0]} | {row[1]} | {row[2]:.2f} | {row[3]:.2f} |")
    return table


if __name__ == "__main__":
    main()

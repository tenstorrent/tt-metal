# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-request timeline of the persistent MoE from a device-profiler capture (TT_METAL_DEVICE_PROFILER=1).

    TT_METAL_DEVICE_PROFILER=1 GLM53_PMOE_ROWS=1 GLM53_PMOE_STEPS=8 pytest .../test_moe_persistent_tp16.py
    python models/experimental/glm53/tests/decode/pmoe_zones.py [profile_log_device.csv] [--chip N] [--skip K]

A MoE chip's request k is everything its RISCs run between their k-th and (k+1)-th FE_GO_WAIT. Times are per chip
(chip clocks are not synchronized), relative to the chip's first go of that request (the earliest FE_GO_WAIT end).
For each zone: the earliest start and latest end over the chip's cores (median over requests), and the summed time
of the zone on its busiest core. The requesters' MOE_REQ_SEND start .. MOE_SUM end is the end-to-end latency.
"""

import collections
import csv
import statistics
import sys

FREQ_MHZ = 1000.0
LEAD = 40.0  # us


def load(path):
    ev = collections.defaultdict(list)  # (chip, x, y, risc) -> [(t, name, is_start)]
    with open(path) as f:
        line = f.readline()
        if "CHIP_FREQ" in line:
            global FREQ_MHZ
            FREQ_MHZ = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        r = csv.reader(f)
        hdr = [h.strip() for h in next(r)]
        ic, ix, iy, ir, it, iz, ity = (
            hdr.index(k)
            for k in (
                "PCIe slot",
                "core_x",
                "core_y",
                "RISC processor type",
                "time[cycles since reset]",
                "zone name",
                "type",
            )
        )
        for row in r:
            name = row[iz].strip()
            if name.endswith("-FW") or name.endswith("-KERNEL"):
                continue
            ty = row[ity].strip()
            if ty not in ("ZONE_START", "ZONE_END"):
                continue
            ev[(int(row[ic]), int(row[ix]), int(row[iy]), row[ir].strip())].append(
                (int(row[it]), name, ty == "ZONE_START")
            )
    return ev


def zones_of(events):
    """[(name, start, end)] from a RISC's start/end events (nested zones matched by name)."""
    events.sort()
    open_ = collections.defaultdict(list)
    out = []
    for t, name, start in events:
        if start:
            open_[name].append(t)
        elif open_[name]:
            out.append((name, open_[name].pop(), t))
    out.sort(key=lambda z: z[1])
    return out


def main():
    args = [a for a in sys.argv[1:]]
    chip_sel = None
    skip = 1
    if "--chip" in args:
        i = args.index("--chip")
        chip_sel = int(args[i + 1])
        del args[i : i + 2]
    if "--skip" in args:
        i = args.index("--skip")
        skip = int(args[i + 1])
        del args[i : i + 2]
    path = args[0] if args else "generated/profiler/.logs/profile_log_device.csv"
    ev = load(path)
    us = lambda c: c / FREQ_MHZ

    per_risc = {k: zones_of(v) for k, v in ev.items()}
    moe_chips = sorted({k[0] for k, z in per_risc.items() if any(n == "FE_GO_WAIT" for n, _, _ in z)})
    req_chips = sorted({k[0] for k, z in per_risc.items() if any(n == "MOE_SUM" for n, _, _ in z)})
    print(f"MoE chips {moe_chips}; requester chips {req_chips}")

    # End to end on the requesters: each request op's MOE_REQ_SEND start .. its MOE_SUM end (requester clock)
    for chip in req_chips[:1]:
        sends = sorted(s for k, z in per_risc.items() if k[0] == chip for n, s, _ in z if n == "MOE_REQ_SEND")
        sums = sorted(e for k, z in per_risc.items() if k[0] == chip for n, _, e in z if n == "MOE_SUM")
        # one MOE_SUM per core summing; take per request the latest end after each send
        lat = []
        for i, s in enumerate(sends):
            nxt = sends[i + 1] if i + 1 < len(sends) else float("inf")
            ends = [e for e in sums if s < e < nxt]
            if ends:
                lat.append(us(max(ends) - s))
        print(f"requester chip {chip}: send->sum per request (us): {[round(x, 1) for x in lat]}")
        req_zone = collections.defaultdict(list)
        for k, z in per_risc.items():
            if k[0] != chip:
                continue
            for n, s, e in z:
                if n.startswith("MOE_"):
                    req_zone[(n, k[1], k[2], k[3])].append(us(e - s))
        for key, v in sorted(req_zone.items()):
            print(f"   {key}: median {statistics.median(v[skip:] or v):.1f} us over {len(v)}")

    for chip in moe_chips if chip_sel is None else [chip_sel]:
        # request boundaries per RISC: its FE_GO_WAIT ends
        reqs = collections.defaultdict(lambda: collections.defaultdict(list))  # k -> name -> [(core,s,e)]
        n_req = 0
        # chip-level request starts (the k-th go on any RISC); a RISC without FE_GO_WAIT (control, link sender) has
        # its zones binned by these, from LEAD us before a request's first go
        per_k = collections.defaultdict(list)
        for key, z in per_risc.items():
            if key[0] == chip:
                for k, e in enumerate(e for n, _, e in z if n == "FE_GO_WAIT"):
                    per_k[k].append(e)
        chip_goes = [min(per_k[k]) - LEAD * FREQ_MHZ for k in sorted(per_k)]
        for key, z in per_risc.items():
            if key[0] != chip:
                continue
            goes = [e for n, _, e in z if n == "FE_GO_WAIT"] or chip_goes
            n_req = max(n_req, len(goes))
            for n, s, e in z:
                if n == "FE_GO_WAIT":
                    k = sum(1 for g in goes if g <= e) - 1
                    reqs[k]["__go"].append((key, s, e))
                    continue
                k = sum(1 for g in goes if g <= s) - 1
                if k >= 0:
                    reqs[k][n].append((key, s, e))
        rows = collections.defaultdict(lambda: collections.defaultdict(list))
        spans = []
        for k in range(skip, n_req - 1):  # the last go is the stop
            r = reqs[k]
            if not r.get("__go"):
                continue
            t0 = min(e for _, _, e in r["__go"])
            last = max((e for n, l in r.items() if n != "__go" for _, _, e in l), default=t0)
            spans.append(us(last - t0))
            for n, l in r.items():
                if n == "__go":
                    goes = [e for _, _, e in l]
                    rows[n]["first"].append(0)
                    rows[n]["last"].append(us(max(goes) - t0))
                    continue
                busiest = collections.Counter()
                for key, s, e in l:
                    busiest[key] += e - s
                rows[n]["first"].append(us(min(s for _, s, _ in l) - t0))
                rows[n]["last"].append(us(max(e for _, _, e in l) - t0))
                rows[n]["busy"].append(us(max(busiest.values())))
                rows[n]["cores"].append(len({key for key, _, _ in l}))
        if not spans:
            continue
        print(
            f"\nMoE chip {chip}: requests {n_req - 1}, span go->last zone end median {statistics.median(spans):.1f} us  {[round(s, 1) for s in spans]}"
        )
        print(f"  {'zone':28s} {'start':>7s} {'end':>7s} {'busiest':>8s} {'cores':>6s}")
        order = sorted(rows.items(), key=lambda kv: statistics.median(kv[1]["first"]))
        for n, d in order:
            med = lambda key: statistics.median(d[key]) if d.get(key) else float("nan")
            print(f"  {n:28s} {med('first'):7.1f} {med('last'):7.1f} {med('busy'):8.1f} {med('cores'):6.0f}")
        if chip_sel is None:
            break


if __name__ == "__main__":
    main()

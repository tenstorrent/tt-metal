#!/usr/bin/env python3
"""t791: turn the device profiler's csv of one test_t791_ops.py profile job into the zone table of that op.

Usage: prof791.py <profile_log_device.csv> <out.json>
Per matmul core (a core with the MM-MATH-ISSUE sum zone of the two matmul compute kernels) and per call: the kernel
span of each processor and every sum zone of the core: the kernels' MM-* sums (unpack: waits for in0, in1, the
partials and the fused-add operand; math: wait for a free Dst, matmul issue; pack: waits for output room and for
math; MM-ADDCMUL-PHASE@<risc>: the whole fused bias and addcmul phase) and the CB API's own, named <zone>@<risc>
(CB-COMPUTE-WAIT-FRONT@TRISC_0: all waits for input; CB-COMPUTE-RESERVE-BACK@TRISC_2: all waits for output room).
Reported per chip as the median over its matmul cores, then as median, min and max over the 32 chips, in ms and as
a share of the math kernel span. op_ms is a chip's span from its first kernel start to its last kernel end, all cores.
The profiler gives every call of every chip its own run id: each chip's first one (the warm call) is dropped;
a chip with one run id only is averaged whole (merged_runs true).
"""
import collections
import json
import statistics
import sys

MATH_ZONE = "MM-MATH-ISSUE"


def main(path, out):
    spans = collections.defaultdict(list)  # (run, chip, core, risc, zone) -> [start or end cycles]
    sums = collections.defaultdict(int)  # (run, chip, core, risc, zone) -> cycles
    counters = collections.defaultdict(lambda: [0, 0])  # (run, chip, core, name) -> [value, ref]
    freq = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("ARCH"):
                freq = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
                continue
            p = line.rstrip("\n").split(",")
            if len(p) < 12 or not p[5].strip().lstrip("-").isdigit():
                continue
            chip, core, risc, run = p[0].strip(), (p[1].strip(), p[2].strip()), p[3].strip(), int(p[7])
            zone, kind = p[10].strip(), p[11].strip()
            if kind in ("ZONE_START", "ZONE_END"):
                if zone.endswith("-KERNEL"):
                    spans[(run, chip, core, risc, zone)].append((kind, int(p[5])))
            elif kind == "ZONE_TOTAL":
                sums[(run, chip, core, risc, zone)] += int(p[6])
            elif kind == "TS_DATA" and p[4].strip() == "9090" and len(p) > 14:
                try:
                    meta = json.loads(",".join(p[14:]).replace(";", ","))
                    c = counters[(run, chip, core, str(meta["counter type"]))]
                    c[0] += int(meta["value"])
                    c[1] += int(meta["ref cnt"])
                except (ValueError, KeyError):
                    pass
    assert freq, "no ARCH header line"
    ms = lambda cycles: cycles / (freq * 1e3)

    chip_runs = collections.defaultdict(set)  # chip -> its run ids, one per call
    for k in sums:
        if k[4] == MATH_ZONE:
            chip_runs[k[1]].add(k[0])
    merged = any(len(r) < 2 for r in chip_runs.values())
    keep = set()
    for r in chip_runs.values():
        keep.update(sorted(r) if len(r) < 2 else sorted(r)[1:])  # a chip's first run is its warm call

    def span(key):  # (total cycles, calls, first start, last end)
        ev = spans.get(key, [])
        starts = sorted(t for kind, t in ev if kind == "ZONE_START")
        ends = sorted(t for kind, t in ev if kind == "ZONE_END")
        n = min(len(starts), len(ends))
        return (sum(ends[:n]) - sum(starts[:n]), n, starts[0] if starts else None, ends[-1] if ends else None)

    per_chip = collections.defaultdict(lambda: collections.defaultdict(list))  # (run, chip) -> metric -> [per core]
    math_cores = {(k[0], k[1], k[2]): k[3] for k in sums if k[4] == MATH_ZONE}
    mm_sums = collections.defaultdict(dict)  # (run, chip, core) -> sum zone -> cycles
    for (r, c, co, risc, zone), total in sums.items():
        name = zone if zone.startswith("MM-") and zone != "MM-ADDCMUL-PHASE" else f"{zone}@{risc}"
        mm_sums[(r, c, co)][name] = mm_sums[(r, c, co)].get(name, 0) + total
    core_counters = collections.defaultdict(dict)  # (run, chip, core) -> counter -> [value, ref]
    for (r, c, co, name), v in counters.items():
        core_counters[(r, c, co)][name] = v
    for (run, chip, core), math_risc in math_cores.items():
        if run not in keep:
            continue
        cyc, calls, _, _ = span((run, chip, core, math_risc, "TRISC-KERNEL"))
        if not calls:
            continue
        m = per_chip[(run, chip)]
        m["math_kernel_ms"].append(ms(cyc / calls))
        m["calls"].append(calls)
        for zone, total in mm_sums[(run, chip, core)].items():
            m[zone + "_ms"].append(ms(total / calls))
            m[zone + "_share"].append(total / cyc if cyc else 0.0)
        for name, (value, ref) in core_counters[(run, chip, core)].items():
            if ref:
                m["ctr_" + name].append(value / ref)
    # the chip's whole span and its data-movement kernels, all cores
    edges = collections.defaultdict(lambda: [None, None])
    other = collections.defaultdict(lambda: collections.defaultdict(list))
    for (run, chip, core, risc, zone) in spans:
        if run not in keep:
            continue
        cyc, calls, first, last = span((run, chip, core, risc, zone))
        if not calls:
            continue
        e = edges[(run, chip)]
        e[0] = first if e[0] is None else min(e[0], first)
        e[1] = last if e[1] is None else max(e[1], last)
        where = "mm" if (run, chip, core) in math_cores else "other"
        other[(run, chip)][f"{where}_{risc}_kernel_ms"].append(ms(cyc / calls))
    for key, (first, last) in edges.items():
        if not merged:
            per_chip[key]["op_ms"].append(ms(last - first))
        for name, values in other[key].items():
            per_chip[key][name + "_max"].append(max(values))
            per_chip[key][name].append(statistics.median(values))

    table = collections.defaultdict(list)  # metric -> [chip medians]
    cores = []
    for key, metrics in per_chip.items():
        cores.append(len(metrics.get("math_kernel_ms", [])))
        for name, values in metrics.items():
            table[name].append(statistics.median(values))
    result = {
        "csv": path,
        "freq_mhz": freq,
        "runs": len(keep),
        "merged_runs": merged,
        "chips_x_runs": len(per_chip),
        "matmul_cores_per_chip": sorted(set(cores)),
        "zones": {
            name: {"median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)}
            for name, v in sorted(table.items())
        },
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[prof791] {path}: runs {result['runs']} merged {merged} chips x runs {len(per_chip)} cores {result['matmul_cores_per_chip']}")
    for name, v in result["zones"].items():
        print(f"[prof791] {name:34s} median {v['median']:10.4f}  min {v['min']:10.4f}  max {v['max']:10.4f}")
    assert per_chip, "no matmul core with sum zones in the csv"


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

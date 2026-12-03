"""The experts + combine program's per-core timeline in the block (lab).

python3 e6_timeline.py <profiler dir> <ops_perf_results csv> <roles json> [op substring, default RoutedExpertsCombine]

The roles json (test_e6_profile, E6_DUMP_ROLES=1) holds the flat roles' virtual coords (gu / down / relays); every other
core of the program is the combine's: "acc" if it runs a compute kernel, else "port/other". Per chip (each call after
the first, median over calls) and role: the kernel start / end (us after the program's first kernel start on the chip),
min / median / max over the role's cores and RISCs; with FLAT_LAB_PROF=1 the flat kernels' wait counters (median core).
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict

FREQ = 1350.0


def main():
    pdir, ops_csv, roles_json = sys.argv[1:4]
    opname = sys.argv[4] if len(sys.argv) > 4 else "RoutedExpertsCombine"
    roles = json.load(open(roles_json))
    role_of = {}
    for r, cores in roles.items():
        for x, y in cores:
            role_of[(x, y)] = r
    runs = {}  # run id -> (device, call index)
    count = defaultdict(int)
    for r in csv.DictReader(open(ops_csv)):
        if opname in r["OP CODE"]:
            d = int(r["DEVICE ID"])
            runs[int(r["GLOBAL CALL COUNT"])] = (d, count[d])
            count[d] += 1
    span = defaultdict(dict)  # run -> (x, y, risc) -> [start, end] (KERNEL zones)
    data = defaultdict(lambda: defaultdict(list))
    with open(f"{pdir}/.logs/profile_log_device.csv") as f:
        next(f)
        for r in csv.DictReader(f, skipinitialspace=True):
            run = int(r["run host ID"])
            if run not in runs:
                continue
            key = (int(r["core_x"]), int(r["core_y"]), r["RISC processor type"])
            z = r["zone name"]
            if r["type"] == "TS_DATA":
                data[run][z].append((key, int(r["data"])))
                continue
            if not z.endswith("-KERNEL"):
                continue
            t = int(r["time[cycles since reset]"])
            s = span[run].setdefault(key, [None, None])
            if r["type"] == "ZONE_START":
                s[0] = t if s[0] is None else min(s[0], t)
            elif r["type"] == "ZONE_END":
                s[1] = t if s[1] is None else max(s[1], t)
    by_dev = defaultdict(list)
    for run, (d, i) in runs.items():
        if i >= 1:
            by_dev[d].append(run)
    for d in sorted(by_dev):
        stats = defaultdict(lambda: defaultdict(list))  # role -> metric -> [per call value]
        waits = defaultdict(lambda: defaultdict(list))
        for run in by_dev[d]:
            sp = span[run]
            if not sp:
                continue
            t0 = min(v[0] for v in sp.values() if v[0] is not None)
            compute_cores = {(x, y) for (x, y, risc) in sp if risc.startswith("TRISC")}
            per_core = {}
            for (x, y, risc), (a, b) in sp.items():
                if a is None or b is None:
                    continue
                c = per_core.setdefault((x, y), [a, b])
                c[0], c[1] = min(c[0], a), max(c[1], b)
            per_role = defaultdict(lambda: ([], []))
            for (x, y), (a, b) in per_core.items():
                role = role_of.get((x, y)) or ("acc" if (x, y) in compute_cores else "port/other")
                per_role[role][0].append((a - t0) / FREQ)
                per_role[role][1].append((b - t0) / FREQ)
            for role, (starts, ends) in per_role.items():
                stats[role]["start_max"].append(max(starts))
                stats[role]["end_min"].append(min(ends))
                stats[role]["end_med"].append(st.median(ends))
                stats[role]["end_max"].append(max(ends))
            stats["program"]["end_max"].append(max(v[1] - t0 for v in sp.values() if v[1]) / FREQ)
            for name, rows in data[run].items():
                by_risc = defaultdict(list)
                for (x, y, risc), v in rows:
                    by_risc[risc].append(v)
                for risc, vals in by_risc.items():
                    waits[f"{name} {risc}"]["med"].append(st.median(vals) / FREQ)
                    waits[f"{name} {risc}"]["max"].append(max(vals) / FREQ)
        print(f"== chip {d}: {len(by_dev[d])} calls, program end {st.median(stats['program']['end_max']):.0f} us")
        for role in ("relays", "gu", "down", "acc", "port/other"):
            if role not in stats:
                continue
            m = {k: st.median(v) for k, v in stats[role].items()}
            print(f"  {role:10s} start<= {m['start_max']:7.1f}  end min {m['end_min']:7.1f} med {m['end_med']:7.1f} "
                  f"max {m['end_max']:7.1f} us")
        for name in sorted(waits):
            if st.median(waits[name]["max"]) < 5:
                continue
            print(f"  wait {name:20s} median core {st.median(waits[name]['med']):7.1f} us  max core "
                  f"{st.median(waits[name]['max']):7.1f}")


if __name__ == "__main__":
    main()

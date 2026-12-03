"""Per-role kernel timeline of flat routed expert runs from the device profiler's per-core log.

python3 models/demos/moe_block/lab_ergo/e4_timeline.py <profiler dir> [case id ...]
Reads <dir>/.logs/profile_log_device.csv and <dir>/e4_roles_<case>.json (written by test_e4_perf), assigns the run host
ids to the cases in order (each case: CALLS runs), and prints per role and RISC: the median over calls (after the first)
of the role's kernel end (us after the op's first kernel start) and the median per-core kernel duration."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

FREQ = 1350.0


def main():
    d = Path(sys.argv[1])
    roles_files = sorted(d.glob("e4_roles_*.json"), key=lambda p: p.stat().st_mtime)
    cases = [json.loads(p.read_text()) for p in roles_files]
    sel = [a for a in sys.argv[2:] if not a.startswith("-")]
    if sel:
        cases = [c for c in cases if c["case"] in sel]
    zones = defaultdict(dict)  # run -> (x, y, risc) -> [start, end]
    data = defaultdict(lambda: defaultdict(list))  # run -> name -> [(x, y, risc, value)] (LAB_REPORT TS_DATA)
    with open(d / ".logs/profile_log_device.csv") as f:
        next(f)
        for r in csv.DictReader(f, skipinitialspace=True):
            z = r["zone name"]
            if r["type"] == "TS_DATA":
                data[int(r["run host ID"])][z].append((int(r["core_x"]), int(r["core_y"]), r["RISC processor type"],
                                                        int(r["data"])))
                continue
            if not z.endswith("-KERNEL"):
                continue
            key = (int(r["core_x"]), int(r["core_y"]), r["RISC processor type"])
            run = int(r["run host ID"])
            t = int(r["time[cycles since reset]"])
            se = zones[run].setdefault(key, [None, None])
            se[0 if r["type"] == "ZONE_START" else 1] = t
    runs = sorted(zones)
    # the flat op's runs: the ones with >= 90 cores (other ops: allocations, copies)
    runs = [r for r in runs if len({k[:2] for k in zones[r]}) >= 90]
    i = 0
    for c in cases:
        n = c["calls"]
        mine = runs[i : i + n]
        i += n
        role_of = {tuple(xy): role for role, xys in c["roles"].items() for xy in xys}
        agg = defaultdict(lambda: defaultdict(list))  # role -> risc -> [(end, dur)] per call
        total, after_last = [], []
        for run in mine[1:]:
            z = zones[run]
            t0 = min(se[0] for se in z.values() if se[0])
            t1 = max(se[1] for se in z.values() if se[1])
            ls = max(se[0] for se in z.values() if se[0])  # (the last core's kernel start: slow dispatch launches
            total.append((t1 - t0) / FREQ)                  #  cores one by one; nothing finishes before all run)
            after_last.append((t1 - ls) / FREQ)
            per = defaultdict(lambda: defaultdict(list))
            for (x, y, risc), (s, e) in z.items():
                if s is None or e is None:
                    continue
                per[role_of.get((x, y), "other")][risc].append(((e - t0) / FREQ, (e - s) / FREQ))
            for role, rr in per.items():
                for risc, v in rr.items():
                    agg[role][risc].append((max(a for a, _ in v), st.median(b for _, b in v)))
        print(f"== {c['case']}: op span {st.median(total):.1f} us, last-start -> end {st.median(after_last):.1f} us "
              f"(median of {len(total)} calls)")
        waits = defaultdict(list)  # (role, name, risc) -> per call [median over cores, max over cores] us
        for run in mine[1:]:
            for name, rows in data[run].items():
                by = defaultdict(list)
                for x, y, risc, v in rows:
                    by[(role_of.get((x, y), "other"), name, risc)].append(v / FREQ)
                for k, v in by.items():
                    waits[k].append((st.median(v), min(v), max(v)))
        for (role, name, risc), v in sorted(waits.items()):
            if max(m for _, _, m in v) < 1.0:
                continue
            print(f"  wait {role:5} {name:10} {risc:7} median core {st.median(a for a, _, _ in v):8.1f} us   "
                  f"min {st.median(b for _, b, _ in v):8.1f}   max {st.median(c for _, _, c in v):8.1f}")
        for role in (("gu", "down", "relays", "other") if "-v" in sys.argv else ()):
            for risc in sorted(agg[role]):
                v = agg[role][risc]
                print(f"  {role:6} {risc:7} end {st.median(a for a, _ in v):8.1f} us   median core kernel "
                      f"{st.median(b for _, b in v):8.1f} us")


if __name__ == "__main__":
    main()

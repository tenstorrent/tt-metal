"""zones.py <device csv> [launch_in_block=3] [launches=6]: per op program with > 1 core, per core and RISC,
KERNEL zone start (cycles from the program's first kernel start) and duration, plus any custom zones."""
import csv
import collections
import sys

p = sys.argv[1]
pick = int(sys.argv[2]) if len(sys.argv) > 2 else 3
launches = int(sys.argv[3]) if len(sys.argv) > 3 else 6
lines = open(p).read().splitlines()[1:]
rows = list(csv.reader(lines))
hdr = [h.strip() for h in rows[0]]
idx = {h: i for i, h in enumerate(hdr)}
by = collections.defaultdict(list)
for r in rows[1:]:
    by[int(r[idx["run host ID"]])].append(r)
ops = []
for rid in sorted(by):
    cores = {(r[idx["core_x"]], r[idx["core_y"]]) for r in by[rid]}
    if len(cores) > 1:
        ops.append(rid)
print(f"{len(ops)} multi-core programs")
for b in range(len(ops) // launches):
    rid = ops[b * launches + pick - 1]
    zs = collections.defaultdict(dict)
    for r in by[rid]:
        key = (int(r[idx["core_x"]]), int(r[idx["core_y"]]), r[idx["RISC processor type"]], r[idx["zone name"]])
        zs[key].setdefault(r[idx["type"]], int(r[idx["time[cycles since reset]"]]))
    t0 = min(v.get("ZONE_START", 1 << 62) for k, v in zs.items() if k[3].endswith("KERNEL"))
    t1 = max(v.get("ZONE_END", 0) for k, v in zs.items() if k[3].endswith("KERNEL"))
    print(f"-- block {b + 1} program {rid}: kernel span {t1 - t0} cyc = {(t1 - t0) / 1.35:.0f} ns")
    per_core = collections.defaultdict(list)
    for k, v in sorted(zs.items()):
        if "ZONE_START" in v and "ZONE_END" in v and not k[3].endswith("-FW"):
            per_core[(k[0], k[1])].append(
                f"{k[2][:2]}{k[2][-1]}:{k[3].replace('-KERNEL', '')}@{v['ZONE_START'] - t0}+{v['ZONE_END'] - v['ZONE_START']}"
            )
    for c in sorted(per_core):
        print(f"   {c}: {'  '.join(per_core[c])}")

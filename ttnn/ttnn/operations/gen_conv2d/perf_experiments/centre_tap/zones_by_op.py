"""Per-op (run host ID) zone summary: per-core total per zone, p50 / max over cores. TRISC_1 + DM RISCs only."""
import csv, sys, collections, statistics

f = sys.argv[1]
with open(f) as fh:
    hdr = fh.readline()
    freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.reader(fh))
cols = [c.strip() for c in rows[0]]
ix = {c: i for i, c in enumerate(cols)}
op = {}
tot = collections.defaultdict(float)
for r in rows[1:]:
    rid = r[ix["run host ID"]].strip()
    core = (r[ix["core_x"]], r[ix["core_y"]])
    risc = r[ix["RISC processor type"]].strip()
    z = r[ix["zone name"]].strip()
    t = int(r[ix["time[cycles since reset]"]])
    ty = r[ix["type"]].strip()
    if risc in ("TRISC_0", "TRISC_2") or z.endswith("-FW"):
        continue
    k = (rid, core, risc, z)
    if ty == "ZONE_START":
        op.setdefault(k, []).append(t)
    elif ty == "ZONE_END" and op.get(k):
        tot[(rid, z, risc, core)] += (t - op[k].pop()) / freq
agg = collections.defaultdict(list)
for (rid, z, risc, core), us in tot.items():
    agg[(rid, z, risc)].append(us)
for rid in sorted({k[0] for k in agg}, key=int):
    print(f"== run host ID {rid}")
    for (r, z, risc), v in sorted(((k, v) for k, v in agg.items() if k[0] == rid), key=lambda kv: -max(kv[1])):
        print(f"  {z:28s} {risc:8s} {statistics.median(v):8.2f} {max(v):8.2f}")

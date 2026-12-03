"""init_cost.py <profile_log_device.csv>: per op program (run host id), median over cores of each TRISC's cycles from
its kernel start to its 'g6_untilize_compute' zone start (the untilize init + the zone's own start), BRISC's first
wait_row_block, and the core's kernel span; one line per variant (programs with an untilize_init zone are the variant)."""
import csv, sys, collections, statistics

rows = list(csv.reader(open(sys.argv[1])))[2:]
by_run = collections.defaultdict(list)
for r in rows:
    by_run[int(r[7])].append(r)
groups = collections.defaultdict(list)
for rid in sorted(by_run):
    rs = by_run[rid]
    names = {r[10].strip() for r in rs}
    if "g6_untilize_compute" not in names:
        continue
    tag = "variant(untilize_init zone)" if "untilize_init" in names else "op"
    per_core = collections.defaultdict(list)
    for r in rs:
        per_core[(r[1].strip(), r[2].strip())].append(r)
    vals = collections.defaultdict(list)
    for core, cr in per_core.items():
        ks, first = {}, {}
        tmin, tmax = None, None
        wait = None
        for r in sorted(cr, key=lambda r: int(r[5])):
            risc, t, name, typ = r[3].strip(), int(r[5]), r[10].strip(), r[11].strip()
            if name.endswith("KERNEL"):
                if typ == "ZONE_START":
                    ks[risc] = t
                    tmin = t if tmin is None else min(tmin, t)
                else:
                    tmax = t if tmax is None else max(tmax, t)
            if name == "g6_untilize_compute" and typ == "ZONE_START" and risc not in first:
                first[risc] = t
            if risc == "BRISC" and name == "wait_row_block":
                if typ == "ZONE_START" and wait is None:
                    wait = [t, None]
                elif typ == "ZONE_END" and wait is not None and wait[1] is None:
                    wait[1] = t
        for risc in ("TRISC_0", "TRISC_1", "TRISC_2"):
            if risc in ks and risc in first:
                vals[risc].append(first[risc] - ks[risc])
        if wait and wait[1]:
            vals["BRISC_first_wait"].append(wait[1] - wait[0])
        if tmin is not None and tmax is not None:
            vals["core_span"].append(tmax - tmin)
    groups[tag].append({k: statistics.median(v) for k, v in vals.items()})
for tag, runs in groups.items():
    runs = runs[1:]  # launch 1 dropped
    keys = runs[0].keys()
    print(tag, " ".join(f"{k}={statistics.median(r[k] for r in runs):.0f}" for k in keys), f"(launches={len(runs)})")

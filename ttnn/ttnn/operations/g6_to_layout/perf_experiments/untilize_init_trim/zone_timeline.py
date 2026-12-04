"""zone_timeline.py <profile_log_device.csv> [core_x core_y]: per program (run host id) that carries a uit sub-zone,
the zone timeline of one core relative to its first kernel start, and per-zone durations (cycles)."""
import csv, sys, collections

path = sys.argv[1]
cx, cy = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("1", "2")
rows = list(csv.reader(open(path)))[2:]
by_run = collections.defaultdict(list)
for r in rows:
    by_run[int(r[7])].append(r)
for rid in sorted(by_run):
    rs = by_run[rid]
    names = {r[10].strip() for r in rs}
    tag = "v8z" if "p_reconfig" in names else ("v1z" if "p_mop" in names else None)
    if tag is None:
        continue
    sel = [r for r in rs if r[1].strip() == cx and r[2].strip() == cy]
    if not sel:
        continue
    ks = [int(r[5]) for r in sel if r[10].strip().endswith("KERNEL") and r[11].strip() == "ZONE_START"]
    t0 = min(ks)
    print(f"--- run {rid} {tag} core ({cx},{cy})")
    open_ = {}
    for r in sorted(sel, key=lambda r: int(r[5])):
        risc, t, name, typ = r[3].strip(), int(r[5]) - t0, r[10].strip(), r[11].strip()
        if "FW" in name:
            continue
        key = (risc, name)
        if typ == "ZONE_START":
            open_[key] = t
            print(f"  {risc:7} {t:6} {name} start")
        else:
            print(f"  {risc:7} {t:6} {name} end   dur={t - open_.get(key, t)}")

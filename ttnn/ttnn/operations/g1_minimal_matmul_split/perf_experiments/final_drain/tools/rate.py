import csv, sys, collections

path, run = sys.argv[1], sys.argv[2]
bin_us = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
f = open(path)
next(f)
rd = csv.reader(f)
next(rd)
ev = collections.defaultdict(list)
open_ = {}
kstart = {}
kend = {}
for r in rd:
    if r[7].strip() != run:
        continue
    core = (int(r[1]), int(r[2]))
    risc = r[3].strip()
    t = int(r[5])
    name = r[10].strip()
    typ = r[11].strip()
    if name.endswith("-KERNEL"):
        (kstart if typ == "ZONE_START" else kend)[(core, risc)] = t
        continue
    k = (core, risc, name)
    if typ == "ZONE_START":
        open_[k] = t
    elif k in open_:
        ev[k].append((open_.pop(k), t))
t0 = min(kstart.values())
us = lambda t: (t - t0) / 1350
cores = sorted({c for c, _ in kstart})
# writer: last 6 wr_write zones = 11 tiles each; reader: rd_tail_batch zones 5 tiles each (if present)
W = int(sys.argv[4]) if len(sys.argv) > 4 else 11
R = 16 - W
hist = collections.Counter()
hw = collections.Counter()
hr = collections.Counter()
for c in cores:
    for s, e in ev[(c, "BRISC", "wr_write")][-6:]:
        hw[int(us(e) // bin_us)] += W * 2048
    rz = ev[(c, "NCRISC", "rd_tail_batch")]
    for s, e in rz[-6:]:
        hr[int(us(e) // bin_us)] += R * 2048
    if not rz:
        e = kend[(c, "NCRISC")]
        hr[int(us(e) // bin_us)] += 6 * R * 2048
keys = sorted(set(hw) | set(hr))
act = collections.Counter()
for c in cores:
    ww = ev[(c, "BRISC", "wr_write")][-6:]
    st = us(ww[0][0])
    en = max(us(kend[(c, "BRISC")]), us(kend[(c, "NCRISC")]))
    for b in range(int(st // bin_us), int(en // bin_us) + 1):
        act[b] += 1
print("bin_start_us  GB/s(writer) GB/s(reader) GB/s(total) active_cores")
for b in keys:
    tw = hw[b] / (bin_us * 1e3)
    tr = hr[b] / (bin_us * 1e3)
    print(f"{b*bin_us:8.1f} {tw:8.0f} {tr:8.0f} {tw+tr:8.0f} {act[b]:4d}")

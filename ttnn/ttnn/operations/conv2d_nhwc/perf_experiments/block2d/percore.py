import csv, sys, collections

# usage: percore.py profile_log_device.csv RISC zone  -> per-core duration (us) as a grid (virtual coords)
path, risc_f, zone_f = sys.argv[1:4]
f = open(path)
f.readline()
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
st, d = {}, {}
for r in rows[1:]:
    if r[ix["RISC processor type"]].strip() != risc_f or r[ix["zone name"]].strip() != zone_f:
        continue
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    t = int(r[ix["time[cycles since reset]"]])
    if r[ix["type"]].strip() == "ZONE_START":
        st[core] = t
    else:
        d[core] = (t - st[core]) / 1350.0
xs = sorted({c[0] for c in d})
ys = sorted({c[1] for c in d})
print("y\\x " + " ".join(f"{x:5d}" for x in xs))
for y in ys:
    print(f"{y:3d} " + " ".join(f"{d.get((x, y), float('nan')):5.2f}" for x in xs))

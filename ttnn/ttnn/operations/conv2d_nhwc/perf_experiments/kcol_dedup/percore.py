"""percore.py <profile_log_device.csv> <risc> <zone>: per-core total of one zone (us), sorted, + units."""
import csv, sys, collections

path, risc_want, zone = sys.argv[1:4]
f = open(path)
f.readline()
rows = list(csv.reader(f))
hdr = [h.strip() for h in rows[0]]
ix = {h: i for i, h in enumerate(hdr)}
st = {}
tot = collections.defaultdict(int)
n = collections.Counter()
for r in rows[1:]:
    if r[ix["RISC processor type"]].strip() != risc_want or r[ix["zone name"]].strip() != zone:
        continue
    core = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    t = int(r[ix["time[cycles since reset]"]])
    if r[ix["type"]].strip() == "ZONE_START":
        st[core] = t
    else:
        tot[core] += t - st.pop(core)
        n[core] += 1
v = sorted(tot.items(), key=lambda kv: -kv[1])
print("slowest", [(c, round(t / 1350, 1), n[c]) for c, t in v[:8]])
print("fastest", [(c, round(t / 1350, 1), n[c]) for c, t in v[-4:]])

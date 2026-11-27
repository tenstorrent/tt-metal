"""Timeline summary of the last op in profile_log_device.csv: per core, the last B landing (rd_barrier end), the last
A round landing (wr_a_wait / wr_a_send end), the compute end (cmp_matmul end) and the kernel end; prints quantiles.
usage: tl.py [csv]"""
import csv, sys, collections, statistics

path = sys.argv[1] if len(sys.argv) > 1 else "generated/profiler/.logs/profile_log_device.csv"
f = open(path)
f.readline()
rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows if r["zone name"] == "cmp_matmul")
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
ends = collections.defaultdict(list)
for r in rows:
    if r["type"] != "ZONE_END":
        continue
    c = (int(r["core_x"]), int(r["core_y"]))
    ends[(c, r["zone name"])].append((int(r["time[cycles since reset]"]) - t0) / 1350.0)
cores = sorted({k[0] for k in ends})


def q(name, pick=max):
    v = [pick(ends[(c, name)]) for c in cores if (c, name) in ends]
    if not v:
        return f"{name}: -"
    v.sort()
    return f"{name}: n={len(v)} min {v[0]:.1f} med {statistics.median(v):.1f} p90 {v[int(0.9*(len(v)-1))]:.1f} max {v[-1]:.1f}"


for z in [
    "rd_barrier",
    "wr_a_wait",
    "wr_a_send",
    "cmp_matmul",
    "wr_final_barrier",
    "TRISC-KERNEL",
    "BRISC-KERNEL",
    "NCRISC-KERNEL",
]:
    print(q(z))
# per-round A landing (k-th wr_a_wait end, median over cores)
w = [sorted(ends[(c, "wr_a_wait")]) for c in cores if (c, "wr_a_wait") in ends]
if w:
    n = min(len(x) for x in w)
    print("A rounds (median wait end):", " ".join(f"{statistics.median([x[i] for x in w]):.1f}" for i in range(n)))
b = [sorted(ends[(c, "rd_barrier")]) for c in cores if (c, "rd_barrier") in ends]
if b:
    n = min(len(x) for x in b)
    print("B deliveries median:", " ".join(f"{statistics.median([x[i] for x in b]):.1f}" for i in range(n)))
    print("B deliveries max   :", " ".join(f"{max([x[i] for x in b]):.1f}" for i in range(n)))

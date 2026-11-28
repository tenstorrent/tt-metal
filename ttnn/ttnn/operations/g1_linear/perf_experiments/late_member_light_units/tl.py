"""Zone instances of chosen logical cores. usage: tl.py csv "x,y x,y ..." [zone substrings...]"""
import csv, sys, collections

path, cores = sys.argv[1], [tuple(map(int, c.split(","))) for c in sys.argv[2].split()]
want = sys.argv[3:] or ["rd_barrier", "cmp_wait_tail", "cmp_kb_tail", "cmp_matmul"]
with open(path) as f:
    f.readline()
    rows = list(csv.DictReader(f, skipinitialspace=True))
last = max(int(r["run host ID"]) for r in rows)
rows = [r for r in rows if int(r["run host ID"]) == last]
t0 = min(
    int(r["time[cycles since reset]"]) for r in rows if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
)
xs = sorted({int(r["core_x"]) for r in rows})
ys = sorted({int(r["core_y"]) for r in rows})
inst = collections.defaultdict(list)
op = {}
for r in sorted(rows, key=lambda r: int(r["time[cycles since reset]"])):
    z = r["zone name"]
    if not any(w == z for w in want):
        continue
    k = (int(r["core_x"]), int(r["core_y"]), r["RISC processor type"], z)
    t = (int(r["time[cycles since reset]"]) - t0) / 1350
    if r["type"] == "ZONE_START":
        op[k] = t
    elif k in op:
        inst[k].append((op.pop(k), t))
for lx, ly in cores:
    c = (xs[lx], ys[ly])
    print(f"core ({lx},{ly})")
    for k in sorted(k for k in inst if k[:2] == c):
        s = inst[k]
        if len(s) > 8:
            s = s[-8:]
        print(f"  {k[2]:7s} {k[3]:14s} " + " ".join(f"{a:.1f}-{b:.1f}" for a, b in s))

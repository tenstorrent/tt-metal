import csv, sys, collections, statistics as st

rows = list(csv.reader(open(sys.argv[1])))[2:]
dev = rows[0][0]
rid = max(int(r[7]) for r in rows if r[0] == dev and r[7].isdigit() and r[10].startswith(("RX-", "XL-", "RW-")))
ev = collections.defaultdict(list)
t0 = None
for r in rows:
    if r[0] != dev or r[7] != str(rid):
        continue
    t = int(r[5])
    t0 = t if t0 is None or t < t0 else t0
for r in rows:
    if r[0] != dev or r[7] != str(rid):
        continue
    n = r[10]
    if n.startswith(("RX-", "XL-", "RW-")):
        ev[(int(r[1]), int(r[2]), n)].append((int(r[5]) - t0) / 1350)


def per(n):
    cores = [k for k in ev if k[2] == n]
    R = max(len(ev[k]) for k in cores)
    return cores, R


print("run", rid, "dev", dev)
for n in ["XL-A", "XL-R", "XL-M", "RW-A0", "RW-R0", "RW-R1", "RW-M1", "RX-C", "RX-X", "RX-W", "RX-E"]:
    cores, R = per(n)
    med = [st.median(ev[k][i] for k in cores if len(ev[k]) > i) for i in range(R)]
    mx = [max(ev[k][i] for k in cores if len(ev[k]) > i) for i in range(R)]
    print(f"{n:6} n={len(cores):3} med", " ".join(f"{x:7.1f}" for x in med))
    print(f'{"":6}       max', " ".join(f"{x:7.1f}" for x in mx))

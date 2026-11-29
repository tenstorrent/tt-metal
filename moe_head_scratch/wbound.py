"""W rounds around the chunk boundary, one column: python3 wbound.py CSV COLUMN_X [FIRST_ROUND] [N]
Per round: when its owner sent it, when the last core pushed it, and who freed the slot it reuses (round - 5) last."""
import csv, collections, sys

f = open(sys.argv[1])
next(f)
cx = sys.argv[2]
R = [r for r in csv.DictReader(f, skipinitialspace=True)]
run = max(int(r["run host ID"]) for r in R if r["zone name"] == "SE-WSEND")
R = [r for r in R if int(r["run host ID"]) == run]
t0 = min(int(r["time[cycles since reset]"]) for r in R)
us = lambda r: (int(r["time[cycles since reset]"]) - t0) / 1350
send, push, cred = {}, collections.defaultdict(dict), collections.defaultdict(dict)
zones = collections.defaultdict(list)
for r in R:
    if r["core_x"] != cx:
        continue
    z, y = r["zone name"], int(r["core_y"])
    if z == "SE-WSEND":
        send[int(r["data"])] = (us(r), y)
    elif z == "SE-WPUSH":
        push[int(r["data"]) - 1][y] = us(r)
    elif z == "SE-WCRED":
        cred[int(r["data"])][y] = us(r)
    elif r["RISC processor type"] == "TRISC_0" and z in ("SE-DP", "SE-FN", "SE-FW", "SE-GU", "SE-DEFFIN", "SE-PREP"):
        zones[y].append((z, r["type"], us(r)))
first = int(sys.argv[3]) if len(sys.argv) > 3 else min(send)
n = int(sys.argv[4]) if len(sys.argv) > 4 else 40
SLOTS = int(sys.argv[5]) if len(sys.argv) > 5 else 3


def doing(y, t):
    open_ = {}
    for z, ty, tt in sorted(zones[y], key=lambda x: x[2]):
        if tt > t:
            break
        if ty == "ZONE_START":
            open_[z] = tt
        else:
            open_.pop(z, None)
    return ",".join(sorted(open_)) or "-"


for r in range(first, first + n):
    if r not in send:
        continue
    st, owner = send[r]
    lp = max(push[r].values()) if push[r] else float("nan")
    c = cred.get(r - SLOTS, {})
    if c:
        ly = max(c, key=c.get)
        print(
            f"r{r:4d} owner y{owner} sent {st:7.1f} landed-all {lp:7.1f} | slot freed (r-SLOTS) last y{ly} at {c[ly]:7.1f} doing {doing(ly, c[ly] - 0.5)}"
        )
    else:
        print(f"r{r:4d} owner y{owner} sent {st:7.1f} landed-all {lp:7.1f}")

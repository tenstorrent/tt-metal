#!/bin/bash
# FastH3 task 1467: model-free wait probe for the route to a lane box. Read only, on blx04; it touches no box: it
# reads blx04's listening sockets and Quad's box-status file. Exit 0 once the loopback ssh forward of yyz2-d35u08
# (127.0.0.1:2253) or of yyz2-d26u02 (127.0.0.1:2254) listens again AND Quad's row of that box says others may run
# device jobs (the field starts with yes: the box answers and no Quad run holds it). Every other result is exit 1
# with the same line. The forwards are kept from the user's workstation; nothing here can bring them back.
#   bash tt-project/t1467/wait1467.sh      (run in the project root)
L=$(ss -ltnH 2> /dev/null)
exec python3 -I - "$L" <<'PY'
import sys
socks = sys.argv[1]
Q = "/home/smarton/quad/results/yyz2-803/box-status.tsv"
rows = {}
try:
    for line in open(Q):
        f = line.rstrip("\n").split("\t")
        if f:
            rows[f[0]] = f
except Exception:
    pass
for box, port in (("d35u08", "2253"), ("d26u02", "2254")):
    r = rows.get(box)
    if ("127.0.0.1:%s " % port) in socks and r is not None and len(r) > 5 and r[5].strip().lower().startswith("yes"):
        print("wait1467: the ssh forward of yyz2-%s listens and Quad's row says yes" % box)
        sys.exit(0)
print("wait1467: waits on the ssh bridge to yyz2-d35u08 or yyz2-d26u02 (loopback forward and Quad's row)")
sys.exit(1)
PY

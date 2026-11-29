"""The down W loop's links, per round, one column: python3 wchain.py CSV COLUMN_X FIRST_DOWN_ROUND DOWN_K_STEPS [SLOTS]
Per round r: credit -> owner's condition, the send, land on every row, the wait for the row's math, the math, pop ->
the credit for round r + SLOTS. Medians over the chunk-0 down rounds, and the row that is last at each link."""
import csv, collections, statistics as st, sys

path, cx, G, KS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
SL = int(sys.argv[5]) if len(sys.argv) > 5 else 3
f = open(path)
next(f)
R = [r for r in csv.DictReader(f, skipinitialspace=True) if r["core_x"] == cx]
run = max(int(r["run host ID"]) for r in R if r["zone name"] == "SE-WSC")
R = [r for r in R if int(r["run host ID"]) == run]
t = lambda r: int(r["time[cycles since reset]"]) / 1350
WSC, WSEND, PUSH, CRED, DK0, DK1 = (
    {},
    {},
    collections.defaultdict(dict),
    collections.defaultdict(dict),
    collections.defaultdict(dict),
    collections.defaultdict(dict),
)
for r in R:
    z, y, d = r["zone name"], int(r["core_y"]), r["data"]
    if z == "SE-WSC":
        WSC[int(d)] = (t(r), y)
    elif z == "SE-WSEND":
        WSEND[int(d)] = t(r)
    elif z == "SE-WPUSH":
        PUSH[int(d) - 1][y] = t(r)
    elif z == "SE-WCRED":
        CRED[int(d)][y] = t(r)
    elif z in ("SE-DK0", "SE-DK1") and r["RISC processor type"] == "TRISC_0":
        p, s = divmod(int(d), 64)
        (DK0 if z == "SE-DK0" else DK1)[G + p * KS + s][y] = t(r)
links = collections.defaultdict(list)
last = collections.defaultdict(collections.Counter)
for rr in sorted(WSC):
    if rr not in DK0 or rr not in WSEND or not PUSH[rr]:
        continue
    cond, owner = WSC[rr]
    if CRED.get(rr):
        cy = max(CRED[rr], key=CRED[rr].get)
        links["credit -> condition"].append(cond - CRED[rr][cy])
        last["last credit"][cy] += 1
    links["condition -> sent"].append(WSEND[rr] - cond)
    ly = max(PUSH[rr], key=PUSH[rr].get)
    links["sent -> landed (last row)"].append(PUSH[rr][ly] - WSEND[rr])
    last["last landed"][ly] += 1
    w = {y: DK0[rr][y] - PUSH[rr][y] for y in DK0[rr] if y in PUSH[rr]}
    links["landed -> math start (median row)"].append(st.median(w.values()))
    links["math (median row)"].append(st.median(DK1[rr][y] - DK0[rr][y] for y in DK1[rr]))
    my = max(DK1[rr], key=DK1[rr].get)
    last["last math end"][my] += 1
    if CRED.get(rr + SL):
        links["math end -> credit r+SL (same row, median)"].append(
            st.median(CRED[rr + SL][y] - DK1[rr][y] for y in DK1[rr] if y in CRED[rr + SL])
        )
    if rr + 1 in WSC:
        links["round period (condition to next condition)"].append(WSC[rr + 1][0] - cond)
print(f"column x={cx}, {len(links['math (median row)'])} rounds")
for k, v in links.items():
    print(f"  {k:45s} med {st.median(v):5.2f}  p90 {sorted(v)[int(0.9 * (len(v) - 1))]:5.2f}  max {max(v):5.2f} us")
for k, c in last.items():
    print(f"  {k}: rows {dict(c.most_common(4))}")

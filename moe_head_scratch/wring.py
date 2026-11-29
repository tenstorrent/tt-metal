"""W rounds on one column: when each round was sent (its sender core) and pushed to compute (per core median); the down passes."""
import csv, sys, collections, statistics as st

M = 1350.0
col = sys.argv[2] if len(sys.argv) > 2 else "6"
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    if r["zone name"] in ("SE-WSEND", "SE-WPUSH", "SE-DP", "SE-GU") or r["zone name"].endswith("-KERNEL"):
        rows[r["run host ID"]].append(r)
run = max((k for k, v in rows.items() if any(r["zone name"] == "SE-WSEND" for r in v)), key=int)
R = rows[run]
chip = R[0]["PCIe slot"]
t0 = min(int(r["time[cycles since reset]"]) for r in R if r["zone name"].endswith("-KERNEL") and r["PCIe slot"] == chip)
end = max(
    int(r["time[cycles since reset]"]) for r in R if r["zone name"].endswith("-KERNEL") and r["PCIe slot"] == chip
)
print(f"head span {(end - t0) / M:.0f} us (chip {chip})")
send = {}
push = collections.defaultdict(list)
for r in R:
    if r["PCIe slot"] != chip or r["core_x"] != col:
        continue
    t = (int(r["time[cycles since reset]"]) - t0) / M
    d = int(r["data"])
    if r["zone name"] == "SE-WSEND":
        send[d] = (t, r["core_y"])
    if r["zone name"] == "SE-WPUSH":
        push[d - 1].append(t)
rounds = sorted(set(send) | set(push))
print(f"column {col}: {len(rounds)} rounds; round: sent@ (row) | pushed med / max")
prev = None
for k in rounds:
    s = send.get(k)
    p = push.get(k, [])
    line = f"{k:4d}: sent {s[0]:6.1f} (y{s[1]}) " if s else f"{k:4d}: sent    -          "
    if p:
        line += f"| pushed {st.median(p):6.1f} / {max(p):6.1f}"
    gap = (s[0] - prev) if s and prev is not None else 0
    if s:
        prev = s[0]
    print(line + (f"   <-- send gap {gap:.1f}" if gap > 5 else ""))

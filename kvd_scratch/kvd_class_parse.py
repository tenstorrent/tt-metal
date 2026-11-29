import sys, re, subprocess, statistics as st

txt = subprocess.run(["strings", sys.argv[1]], capture_output=True, text=True).stdout
f = 1350.0
rows = {}
for l in txt.splitlines():
    m = re.search(r"(\d+:\d+)-\d+:(BR|NC): (KVE|KVL|KVN|KVW) (.*)", l)
    if m:
        v = list(map(int, m.group(4).split()))
        rows.setdefault(m.group(3), []).append((m.group(1), v))
# group by worker start (v[3]); take the last 3 calls
starts = sorted({v[3] for _, v in rows.get("KVE", [])})
groups = []
for x in starts:
    if not groups or x - groups[-1][-1] > 50000:
        groups.append([x])
    else:
        groups[-1].append(x)
for g in groups[-3:]:
    lo, hi = g[0], g[-1]
    base = lo
    print(f"call @ {lo}")
    for key, nm in (("KVL", "first land"), ("KVE", "END"), ("KVN", "slots")):
        recs = [v for _, v in rows[key] if lo <= v[3] <= hi]
        out = []
        for c in range(9):
            vals = [v[4 + c] for v in recs if v[4 + c]]
            if not vals:
                out.append("    -   ")
                continue
            if key == "KVN":
                out.append(f"{sum(vals):5d}/{max(vals):3d}")
            else:
                out.append(f"{(st.median(vals)-base)/f:5.1f}/{(max(vals)-base)/f:5.1f}")
        print(f"  {nm:10s} " + " ".join(f"c{c}:{o}" for c, o in enumerate(out)))

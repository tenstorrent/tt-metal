"""Port sender per chunk: x gather span (2000+..3000+ marks), CB-0 wait, EDM slot wait, packets; medians over ports/chips."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    if r["zone name"] in ("SE-PORT", "SE-PCB", "SE-PSL", "SE-PNP", "SE-PPL", "SE-PPS", "SE-PPI", "SE-PLK"):
        rows[r["run host ID"]].append(r)
run = max(rows, key=int)
R = rows[run]
per = collections.defaultdict(list)  # (chip, x, y) -> [(t, name, data)]
for r in R:
    per[(r["PCIe slot"], r["core_x"], r["core_y"])].append(
        (int(r["time[cycles since reset]"]), r["zone name"], int(r["data"]))
    )
out = collections.defaultdict(list)
for k, v in per.items():
    v.sort()
    chunk = -1
    start = {}
    for t, n, d in v:
        if n == "SE-PORT" and 2000 <= d < 3000 and d % 100 == 0:
            start[(d - 2000) // 100] = t
        if n == "SE-PORT" and 3000 <= d < 4000:
            chunk = d - 3000
            out[(chunk, "span")].append((t - start.get(chunk, t)) / M)
        if n == "SE-PCB":
            out[(chunk, "cb")].append(d / M)
        if n == "SE-PSL":
            out[(chunk, "slot")].append(d / M)
        if n == "SE-PNP":
            out[(chunk, "pk")].append(d)
        if n == "SE-PPL":
            out[(chunk, "poll")].append(d / M)
        if n == "SE-PPS":
            out[(chunk, "polls")].append(d / M)
        if n == "SE-PPI":
            out[(chunk, "idle")].append(d)
        if n == "SE-PLK":
            out[(chunk, "lk")].append(d)
for c in sorted({c for c, _ in out}):
    pk = st.median(out[(c, "pk")])
    sp = st.median(out[(c, "span")])
    print(
        f"chunk {c}: ports {len(out[(c,'span')])} gather span med {sp:6.1f} max {max(out[(c,'span')]):6.1f} us | "
        f"CB-0 wait med {st.median(out[(c,'cb')]):6.1f} | slot wait med {st.median(out[(c,'slot')]):6.1f} max {max(out[(c,'slot')]):6.1f} us | "
        f"logits/credit polls med {st.median(out[(c,'poll')]) if out[(c,'poll')] else 0:6.1f} us (inside CB wait) [sending {st.median(out[(c,'polls')]):5.1f} us, {st.median(out[(c,'lk')]):.0f} logits packets, {st.median(out[(c,'idle')]):.0f} idle polls] | packets med {pk:.0f} -> {sp/pk*1000 if pk else 0:.0f} ns/packet, busy {(sp-st.median(out[(c,'cb')])-st.median(out[(c,'slot')]))/pk*1000 if pk else 0:.0f} ns/packet"
    )

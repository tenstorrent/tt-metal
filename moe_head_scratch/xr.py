"""Row dataflow x rounds per chunk (XR-* counters, every engine core): medians over cores; per send cost."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    if r["zone name"].startswith("XR-"):
        rows[r["run host ID"]].append(r)
run = max(rows, key=int)
per = collections.defaultdict(list)
for r in rows[run]:
    per[(r["PCIe slot"], r["core_x"], r["core_y"])].append(
        (int(r["time[cycles since reset]"]), r["zone name"][3:], int(r["data"]))
    )
out = collections.defaultdict(list)
for k, v in per.items():
    v.sort()
    idx = collections.Counter()
    for t, n, d in v:
        c = idx[n]
        idx[n] += 1
        out[(c, n)].append(d)
for c in sorted({c for c, _ in out}):
    ns = out[(c, "NSEND")]
    send = [x / M for x in out[(c, "SEND")]]
    per_send = [s / n for s, n in zip(send, ns) if n]
    print(
        f"chunk {c}: cores {len(ns)} | sends/core med {st.median(ns):.0f} | send med {st.median(send):6.1f} max {max(send):6.1f} us "
        f"({st.median(per_send):.2f} us a send) | recv med {st.median(out[(c,'RECV')])/M:6.1f} | reserve med {st.median(out[(c,'RSV')])/M:6.1f} "
        f"| xready wait med {st.median(out[(c,'XRDY')])/M:6.1f} us"
    )
    senders = [i for i, n in enumerate(ns) if n]
    xr = sorted(out[(c, "XRDY")][i] / M for i in senders)
    print(
        f"    owners {len(senders)}: x-ready (gather) wait med {st.median(xr):.1f} max {xr[-1]:.1f} us; "
        f"recv med {st.median([out[(c,'RECV')][i]/M for i in senders]):.1f} us"
    )
    for part in ("SACK", "SMC", "SFEN"):
        v = [out[(c, part)][i] / M / ns[i] for i in senders]
        print(f"    send part {part}: {st.median(v):.2f} us a send (med over senders)")

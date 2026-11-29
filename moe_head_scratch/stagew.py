"""Port stager per (chunk, entry): span and waits (reserve = sender slow, load = own x loaded, arrive = upstream relay, barrier = NoC reads), medians over ports."""
import csv, sys, collections, statistics as st

M = 1350.0
f = open(sys.argv[1])
next(f)
rd = csv.DictReader(f, skipinitialspace=True)
rows = collections.defaultdict(list)
for r in rd:
    if r["zone name"].startswith("SG-"):
        rows[r["run host ID"]].append(r)
run = max(rows, key=int)
out = collections.defaultdict(list)
for r in rows[run]:
    d = int(r["data"])
    out[(d >> 28, (d >> 24) & 15, r["zone name"][3:])].append((d & 0xFFFFFF) / M)
for c, e in sorted({(c, e) for c, e, _ in out}):
    print(
        f"chunk {c} entry {e}: n {len(out[(c,e,'SPAN')])} "
        + " ".join(
            f"{n.lower()} {st.median(out[(c,e,n)]):6.1f}/{max(out[(c,e,n)]):6.1f}"
            for n in ("SPAN", "RSV", "LOAD", "ARR", "BAR")
        )
        + " us (med/max)"
    )

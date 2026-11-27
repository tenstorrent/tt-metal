"""Per-core unit-0 anatomy: first-fill read time (writer_fill_reads #0), unit-0 output-write time
(writer_unit #0 end - writer_first_wait #0 end), write start time. usage: unit0.py <csv>"""
import collections, csv, sys

f = open(sys.argv[1])
first = f.readline()
freq = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
rd = csv.reader(f)
hdr = [h.strip() for h in next(rd)]
ix = {h: i for i, h in enumerate(hdr)}
runs = collections.defaultdict(list)
for r in rd:
    runs[r[ix["run host ID"]].strip()].append(r)


def span(rows):
    ts = [int(r[ix["time[cycles since reset]"]]) for r in rows if r[ix["zone name"]].strip().endswith("-KERNEL")]
    return max(ts) - min(ts) if ts else 0


rows = runs[max(runs, key=lambda k: span(runs[k]))]
ev = collections.defaultdict(lambda: collections.defaultdict(list))
st = {}
t0 = min(int(r[ix["time[cycles since reset]"]]) for r in rows if r[ix["zone name"]].strip().endswith("-KERNEL"))
for r in sorted(rows, key=lambda r: int(r[ix["time[cycles since reset]"]])):
    c = (int(r[ix["core_x"]]), int(r[ix["core_y"]]))
    risc = r[ix["RISC processor type"]].strip()
    n = r[ix["zone name"]].strip()
    t = (int(r[ix["time[cycles since reset]"]]) - t0) / freq
    typ = r[ix["type"]].strip()
    k = (c, risc, n)
    if typ == "ZONE_START":
        st[k] = t
    elif typ == "ZONE_END" and k in st:
        ev[c][(risc, n)].append((st.pop(k), t))
cores = sorted(ev)


def g(title, val):
    xs = sorted({c[0] for c in cores})
    ys = sorted({c[1] for c in cores})
    print(title)
    print("     " + "".join(f"{x:>6d}" for x in xs))
    for y in ys:
        print(f"  {y:2d} " + "".join(f"{val[(x,y)]:6.1f}" if (x, y) in val else "     ." for x in xs))


fill0 = {c: ev[c][("BRISC", "writer_fill_reads")][0][1] - ev[c][("BRISC", "writer_fill_reads")][0][0] for c in cores}
wr0 = {c: ev[c][("BRISC", "writer_unit")][0][1] - ev[c][("BRISC", "writer_first_wait")][0][1] for c in cores}
ws0 = {c: ev[c][("BRISC", "writer_first_wait")][0][1] for c in cores}
wr1 = {c: ev[c][("BRISC", "writer_unit")][1][1] - ev[c][("BRISC", "writer_first_wait")][1][1] for c in cores}
end = {c: ev[c][("BRISC", "BRISC-KERNEL")][0][1] for c in cores}
g("first fill read (us)", fill0)
g("unit-0 output write (us)", wr0)
g("unit-0 write start (us)", ws0)
g("unit-1 output write (us)", wr1)
g("end", end)

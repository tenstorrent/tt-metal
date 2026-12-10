"""One matmul core's per-item timeline: TRISC_0 c_item / c_arr_wait (us from the chip's first kernel start).
usage: python3 core_timeline.py csv dev x y"""
import csv, sys, collections

path, dev, cx, cy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
with open(path) as f:
    next(f)
    r = csv.reader(f)
    hdr = [h.strip() for h in next(r)]
    rows = [x for x in r]
I = {h: i for i, h in enumerate(hdr)}
last = max(int(x[I["run host ID"]]) for x in rows if int(x[I["PCIe slot"]]) == dev)
ev = [x for x in rows if int(x[I["PCIe slot"]]) == dev and int(x[I["run host ID"]]) == last]
t0 = min(int(x[I["time[cycles since reset]"]]) for x in ev if x[I["zone name"]].endswith("-KERNEL"))
ev = [x for x in ev if int(x[I["core_x"]]) == cx and int(x[I["core_y"]]) == cy]
ev.sort(key=lambda x: int(x[I["time[cycles since reset]"]]))
open_ = {}
out = collections.defaultdict(list)
for x in ev:
    key = (x[I["RISC processor type"]], x[I["zone name"]])
    t = (int(x[I["time[cycles since reset]"]]) - t0) / 1350
    if x[I["type"]] == "ZONE_START":
        open_.setdefault(key, []).append(t)
    elif x[I["type"]] == "ZONE_END" and open_.get(key):
        out[key].append((open_[key].pop(), t))
for k in (
    ("TRISC_0", "c_item"),
    ("TRISC_0", "c_arr_wait"),
    ("TRISC_2", "c_item"),
    ("NCRISC", "rd_w_load"),
    ("NCRISC", "rd_a_reserve"),
    ("BRISC", "wr_store"),
):
    print(f"{k[0]:7s} {k[1]:12s} " + " ".join(f"[{s:5.1f},{e:5.1f}]" for s, e in out.get(k, [])))

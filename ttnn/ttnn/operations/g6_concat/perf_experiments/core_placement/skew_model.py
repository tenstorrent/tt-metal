# skew_model.py <profile_log_device.csv of a 110-core run> [more csv ...]
# Per-core kernel start offset (median over launches 2.., relative to the earliest core of each launch),
# averaged over the given runs, then the start skew (max - min offset over the used cores) that each
# placement rule would pay for N cores. Physical x 1..6 = logical 0..5, 11..15 = logical 6..10 on this chip;
# physical y 2..11 = logical 0..9. Pure host analysis, no device.
import csv
import json
import statistics
import sys
from collections import defaultdict

PX = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]
PY = list(range(2, 12))
GX, GY = len(PX), len(PY)


def offsets(path):
    rows = list(csv.reader(open(path)))[2:]
    st = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[10].endswith("-KERNEL") and r[11] == "ZONE_START":
            st[int(r[7])][(int(r[1]), int(r[2]))].append(int(r[5]))
    rel = defaultdict(list)
    for run in sorted(st)[1:]:
        t0 = min(min(v) for v in st[run].values())
        for c, v in st[run].items():
            rel[c].append(min(v) - t0)
    return {c: statistics.median(v) for c, v in rel.items()}


def logical_offsets(paths):
    per = [offsets(p) for p in paths]
    out = {}
    for lx, px in enumerate(PX):
        for ly, py in enumerate(PY):
            out[(lx, ly)] = statistics.mean(o[(px, py)] for o in per)
    return out


def order_row():
    return [(x, y) for y in range(GY) for x in range(GX)]


def order_col():
    return [(x, y) for x in range(GX) for y in range(GY)]


def order_cols(col_order):
    return [(x, y) for x in col_order for y in range(GY)]


def skew(off, cores):
    v = [off[c] for c in cores]
    return max(v) - min(v)


def best_window(off, n):
    s = sorted(off, key=lambda c: off[c])
    best = None
    for i in range(len(s) - n + 1):
        w = s[i : i + n]
        k = off[w[-1]] - off[w[0]]
        if best is None or k < best[0]:
            best = (k, w)
    return best


if __name__ == "__main__":
    off = logical_offsets(sys.argv[1:])
    colmin = {x: min(off[(x, y)] for y in range(GY)) for x in range(GX)}
    print("column min offset (logical x: phys x: cycles):", {f"{x}:{PX[x]}": round(colmin[x]) for x in range(GX)})
    by_start = sorted(range(GX), key=lambda x: statistics.mean(off[(x, y)] for y in range(GY)))
    print("columns by mean start:", [PX[x] for x in by_start])
    rules = {
        "row": order_row(),
        "col": order_col(),
        "col_by_start": order_cols(by_start),
    }
    print("N    " + "  ".join(f"{k:>12s}" for k in rules) + "   window")
    for n in [1, 2, 3, 4, 8, 15, 16, 20, 24, 30, 32, 40, 48, 56, 64, 72, 80, 96, 110]:
        line = f"{n:<4d} " + "  ".join(f"{skew(off, o[:n]):12.0f}" for o in rules.values())
        line += f"   {best_window(off, n)[0]:6.0f}"
        print(line)
    json.dump(
        {f"{x},{y}": v for (x, y), v in off.items()}, open(sys.argv[0].replace(".py", "_offsets.json"), "w"), indent=0
    )

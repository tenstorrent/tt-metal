"""route_aware_write_split table generator (host only, no device).

Physical geometry of the bench box (Blackhole p300c, probed with tt-probe): logical x -> physical NoC0 column PX[x],
logical y -> physical row y + 2; DRAM columns 0 / 9; per-bank DRAM endpoints per NoC (the DRAM column cell in the row
of the bank's optimal worker, get_optimal_dram_bank_to_logical_worker_assignment).

usage:
  gen.py calib <zones.csv> <prev.json|-> <out.json> [damp]   per-core pct from measured per-RISC write rates
  gen.py hopmask <out.json> [lo hi]                          per-(core, bank) mask by NoC hop count, share clamped
  gen.py hopfrac <out.json> [lo hi]                          per-(core, bank) pct from relative hop counts
  gen.py lin <out.json> <pct_west> <pct_east>                per-core pct linear in physical column
"""
import collections, csv, json, sys

PX = [1, 3, 4, 5, 6, 7, 10, 12, 13, 14, 15]
NX, NY = 17, 12
EP0 = [(0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6)]  # NoC0 endpoints (phys)
EP1 = [(0, 2), (0, 10), (0, 4), (0, 7), (9, 2), (9, 10), (9, 4), (9, 7)]  # NoC1 endpoints (phys)
TILES, BASE = 256, 30


def hops0(c, e):  # NoC0: east (+x) then south (+y)
    return (e[0] - c[0]) % NX + (e[1] - c[1]) % NY


def hops1(c, e):  # NoC1: north (-y) then west (-x)
    return (c[1] - e[1]) % NY + (c[0] - e[0]) % NX


def zone_sums(path):
    lines = open(path).read().splitlines()
    rows = list(csv.reader(lines[1:]))
    hdr = [h.strip() for h in rows[0]]
    ix = {h: i for i, h in enumerate(hdr)}
    by_run = collections.defaultdict(list)
    for r in rows[1:]:
        by_run[r[ix["run host ID"]].strip()].append(r)
    span = lambda rs: max(int(r[ix["time[cycles since reset]"]]) for r in rs) - min(
        int(r[ix["time[cycles since reset]"]]) for r in rs
    )
    rs = by_run[max(by_run, key=lambda k: span(by_run[k]))]
    open_, acc = {}, collections.defaultdict(float)
    for r in rs:
        key = (
            int(r[ix["core_x"]]),
            int(r[ix["core_y"]]),
            r[ix["RISC processor type"]].strip(),
            r[ix["zone name"]].strip(),
        )
        t = int(r[ix["time[cycles since reset]"]])
        if r[ix["type"]].strip() == "ZONE_START":
            open_.setdefault(key, []).append(t)
        elif open_.get(key):
            acc[key] += t - open_[key].pop()
    return acc


def cores():
    return [(x, y) for y in range(10) for x in range(11)]


def main():
    cmd = sys.argv[1]
    spec = {"mode": 1, "pct": {}, "default": BASE}
    if cmd == "calib":
        acc = zone_sums(sys.argv[2])
        prev = json.load(open(sys.argv[3])) if sys.argv[3] != "-" else {"pct": {}}
        damp = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
        for x, y in cores():
            p = prev["pct"].get(f"{x},{y}", BASE) / 100
            px, py = PX[x], y + 2
            t1, t0 = acc[(px, py, "BRISC", "wr_write")], acc[(px, py, "NCRISC", "rd_split_write")]
            r1, r0 = (1 - p) * TILES / t1, p * TILES / t0  # tiles per cycle
            s = r0 / (r0 + r1)
            s = p + damp * (s - p)
            spec["pct"][f"{x},{y}"] = int(round(min(max(s, 0.1), 0.75) * 100))
    elif cmd == "lin":
        w, e = int(sys.argv[3]), int(sys.argv[4])
        for x, y in cores():
            spec["pct"][f"{x},{y}"] = int(round(w + (e - w) * (PX[x] - 1) / 14))
    elif cmd == "hopsplit":  # per core: the 4 banks with the larger NoC0 hop advantage at hi %, the rest at lo %
        hi, lo = int(sys.argv[3]), int(sys.argv[4])
        hi_east = int(sys.argv[5]) if len(sys.argv) > 5 else hi  # (cores east of DRAM column 9)
        spec = {"mode": 2, "bpct": {}, "default": BASE, "bstag": 1}
        for x, y in cores():
            c = (PX[x], y + 2)
            adv = [hops1(c, EP1[b]) - hops0(c, EP0[b]) for b in range(8)]
            order = sorted(range(8), key=lambda b: (-adv[b], b))
            pct = [lo] * 8
            for b in order[:4]:
                pct[b] = hi_east if PX[x] > 9 else hi
            spec["bpct"][f"{x},{y}"] = pct
    elif cmd in ("hopmask", "hopfrac"):
        lo, hi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.25, 0.625)
        spec = {"mode": 2, "bpct": {}, "default": BASE, "bstag": 1}
        for x, y in cores():
            c = (PX[x], y + 2)
            adv = [hops1(c, EP1[b]) - hops0(c, EP0[b]) for b in range(8)]  # > 0: NoC0 shorter
            if cmd == "hopmask":
                order = sorted(range(8), key=lambda b: -adv[b])
                k = sum(a > 0 for a in adv)
                k = min(max(k, round(lo * 8)), round(hi * 8))
                pct = [0] * 8
                for b in order[:k]:
                    pct[b] = 100
            else:
                h0 = [hops0(c, EP0[b]) + 1 for b in range(8)]
                h1 = [hops1(c, EP1[b]) + 1 for b in range(8)]
                raw = [h1[b] / (h0[b] + h1[b]) for b in range(8)]  # share inverse to hop count
                m = sum(raw) / 8
                tgt = min(max(m, lo), hi)
                pct = [int(round(min(max(r * tgt / m, 0.0), 1.0) * 100)) for r in raw]
            spec["bpct"][f"{x},{y}"] = pct
    import os

    if spec["mode"] == 1 and os.environ.get("RA_MEAN"):  # renormalize the mean reader share over the cores
        tgt = float(os.environ["RA_MEAN"])
        for _ in range(20):
            m = sum(spec["pct"].values()) / len(spec["pct"])
            spec["pct"] = {k: int(round(min(max(v * tgt / m, 5), 80))) for k, v in spec["pct"].items()}
    out = sys.argv[2] if cmd != "calib" else sys.argv[4]
    json.dump(spec, open(out, "w"), indent=0)
    # print the per-core reader share map
    for y in range(6):
        vals = []
        for x in range(11):
            k = f"{x},{y}"
            if spec["mode"] == 1:
                vals.append(f"{spec['pct'].get(k, BASE):4d}" if (x, y) in cores() else "   -")
            else:
                v = spec["bpct"].get(k)
                vals.append(f"{sum(v) / 8:4.0f}" if v else "   -")
        print(f"y={y}", " ".join(vals))


main()

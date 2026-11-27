#!/usr/bin/env python3
"""t847: name every program of one test_t847_small.py profile job and give its device time.

Usage: sum847.py <profile_log_device.csv> <profile.json> <out.json>
The profiler's run id of a program is its device-operation id << 10 | chip. profile.json holds, per measured block
call, the id range of the call and of every labelled part of the forward (test_t847_small.py). A program's name is
its innermost label plus its position among that label's programs in the call (gather#2 = the third program issued
by _gather_rows). Its time on a chip is the span from its first kernel start to its last kernel end over all cores
of the chip; reported as the median, fastest and slowest chip of the median over the measured calls, with the
number of cores that ran a kernel. block_span is a chip's span from the call's first kernel start to its last
kernel end; sum_of_programs adds the programs' spans (they can overlap on different cores, or leave gaps).
"""
import collections
import json
import statistics
import sys

ID_BITS = 10  # DEVICE_ID_NUM_BITS, tt_metal/impl/profiler/tt_metal_profiler.cpp


def main(csv, meta_path, out):
    meta = json.load(open(meta_path))
    edges = {}  # (op id, chip) -> [first kernel start, last kernel end]
    cores = collections.defaultdict(set)  # (op id, chip) -> cores with a kernel
    freq = None
    with open(csv, errors="replace") as f:
        for line in f:
            if line.startswith("ARCH"):
                freq = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
                continue
            p = line.split(",", 12)
            if len(p) < 12 or not p[10].strip().endswith("-KERNEL"):
                continue
            kind = p[11].strip()
            if kind not in ("ZONE_START", "ZONE_END"):
                continue
            key, t = (int(p[7]) >> ID_BITS, p[0].strip()), int(p[5])
            e = edges.setdefault(key, [t, t])
            e[0], e[1] = min(e[0], t), max(e[1], t)
            cores[key].add((p[1], p[2]))
    assert freq, "no ARCH header line"
    ms = lambda cycles: cycles / (freq * 1e3)
    chips = sorted({chip for _, chip in edges})

    per_program = collections.defaultdict(lambda: collections.defaultdict(list))  # name -> chip -> [ms per call]
    order, ncores = {}, collections.defaultdict(list)
    block_span, block_sum = collections.defaultdict(list), collections.defaultdict(list)
    for call in meta["calls"]:
        seen = collections.Counter()
        ids = [i for i in range(call["first"], call["last"]) if any((i, c) in edges for c in chips)]
        for pos, i in enumerate(ids):
            inner = [r for r in call["ranges"] if r[1] <= i < r[2]]
            label = min(inner, key=lambda r: r[2] - r[1])[0] if inner else "block"
            name = f"{label}#{seen[label]}"
            seen[label] += 1
            order.setdefault(name, pos)
            for c in chips:
                if (i, c) in edges:
                    per_program[name][c].append(ms(edges[(i, c)][1] - edges[(i, c)][0]))
                    ncores[name].append(len(cores[(i, c)]))
        for c in chips:
            mine = [edges[(i, c)] for i in ids if (i, c) in edges]
            if mine:
                block_span[c].append(ms(max(e[1] for e in mine) - min(e[0] for e in mine)))
                block_sum[c].append(ms(sum(e[1] - e[0] for e in mine)))

    def over_chips(by_chip):
        v = [statistics.median(x) for x in by_chip.values()]
        return {"median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)}

    programs = [
        {"pos": order[n], "name": n, "cores": int(statistics.median(ncores[n])), **over_chips(per_program[n])}
        for n in sorted(per_program, key=order.get)
    ]
    groups = collections.defaultdict(float)
    for p in programs:
        groups[p["name"].split("#")[0]] += p["median"]
    result = {
        "csv": csv,
        "freq_mhz": freq,
        "rows": meta["rows"],
        "tilerow": meta["tilerow"],
        "calls": len(meta["calls"]),
        "chips": len(chips),
        "wall_ms": [round(c["wall_ms"], 2) for c in meta["calls"]],
        "block_span_ms": over_chips(block_span),
        "sum_of_programs_ms": over_chips(block_sum),
        "programs": programs,
        "by_label_ms": {k: round(v, 4) for k, v in groups.items()},
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[sum847] {csv}: rows {meta['rows']} tilerow {meta['tilerow']} calls {result['calls']} chips {len(chips)}")
    print(f"[sum847] wall ms per profiled call {result['wall_ms']}")
    print(f"[sum847] block span per chip, ms: {result['block_span_ms']}; sum of programs: {result['sum_of_programs_ms']}")
    print(f"[sum847] {'pos':>3} {'program':28s} {'cores':>5} {'median':>9} {'min':>9} {'max':>9}  ms per call")
    for p in programs:
        print(f"[sum847] {p['pos']:3d} {p['name']:28s} {p['cores']:5d} {p['median']:9.4f} {p['min']:9.4f} {p['max']:9.4f}")
    for k, v in result["by_label_ms"].items():
        print(f"[sum847] label {k:24s} {v:9.4f} ms per block call")
    assert programs, "no program of the measured calls in the csv"


if __name__ == "__main__":
    main(*sys.argv[1:4])

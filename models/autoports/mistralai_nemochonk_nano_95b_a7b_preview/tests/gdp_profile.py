"""Summarize a device-profiler CSV (TT_METAL_DEVICE_PROFILER=1) for the GDP decode stage: per program run, the
device span (first kernel start to last kernel end over all cores), and the mean per-item duration of each
`gdp-*` compute zone (TRISC_1 = math thread).  python gdp_profile.py PROFILE_LOG_DEVICE_CSV [--skip N]"""
import collections
import csv
import statistics
import sys


def main(path, skip=2):
    with open(path) as f:
        head = f.readline()
        mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = list(csv.reader(f))
    hdr = [h.strip() for h in rows[0]]
    ix = {h: i for i, h in enumerate(hdr)}
    open_ = {}
    zones = collections.defaultdict(list)
    runs = collections.defaultdict(lambda: [float("inf"), 0.0])
    for r in rows[1:]:
        r = [x.strip() for x in r]
        key = (r[ix["PCIe slot"]], r[ix["core_x"]], r[ix["core_y"]], r[ix["RISC processor type"]], r[ix["zone name"]])
        t = int(r[ix["time[cycles since reset]"]])
        run = (r[ix["PCIe slot"]], r[ix["run host ID"]])
        if r[ix["type"]] == "ZONE_START":
            open_[key] = t
        elif r[ix["type"]] == "ZONE_END" and key in open_:
            t0 = open_.pop(key)
            name = key[4]
            if name.endswith("-KERNEL"):
                runs[run][0] = min(runs[run][0], t0)
                runs[run][1] = max(runs[run][1], t)
            if name.startswith(("gdp-", "d-", "c1-", "c2-", "c3-")) or name.endswith("-KERNEL"):
                zones[(name, key[3])].append((run, (t - t0) / mhz))
    by_chip = collections.defaultdict(list)
    for (chip, rid), (a, b) in sorted(runs.items(), key=lambda kv: int(kv[0][1])):
        by_chip[chip].append((b - a) / mhz)
    for chip, spans in by_chip.items():
        s = spans[skip:] or spans
        print(f"chip {chip}: {len(spans)} runs, device span median {statistics.median(s):.2f} us "
              f"(min {min(s):.2f}, max {max(s):.2f})")
    for (name, risc), v in sorted(zones.items()):
        d = [x for _, x in v]
        print(f"  {name:16s} {risc:8s} n={len(d):5d} mean {statistics.mean(d):8.2f} us  median "
              f"{statistics.median(d):8.2f}  max {max(d):8.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 2)

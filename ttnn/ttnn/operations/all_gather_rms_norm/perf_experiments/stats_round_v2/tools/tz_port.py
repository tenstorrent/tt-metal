"""per chip, last traced call: kernel start (BRISC/NCRISC) of port cores vs the chip's first kernel start, and the
first zone start on each port BRISC"""
import collections, csv, sys

path = sys.argv[1]
with open(path) as f:
    freq = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    rows = list(csv.DictReader((l.replace(", ", ",") for l in f)))
by = collections.defaultdict(list)
for r in rows:
    by[r["PCIe slot"]].append(r)
for dev, rs in sorted(by.items()):
    ks = sorted(
        int(r["time[cycles since reset]"])
        for r in rs
        if r["zone name"].endswith("-KERNEL") and r["type"] == "ZONE_START"
    )
    # last call: starts within 3 us chain at the end
    c = [ks[-1]]
    for t in reversed(ks[:-1]):
        if c[-1] - t > 3 * freq:
            break
        c.append(t)
    t0 = min(c)
    ports = {(r["core_x"], r["core_y"]) for r in rs if r["zone name"].startswith("ps_")}
    out = []
    for p in sorted(ports):
        z = {}
        for r in rs:
            if (r["core_x"], r["core_y"]) != p or r["type"] != "ZONE_START":
                continue
            t = int(r["time[cycles since reset]"])
            if t < t0:
                continue
            key = (r["RISC processor type"], r["zone name"])
            z.setdefault(key, t)
        s = " ".join(
            f"{k[0][:2]}:{k[1]}={(v - t0) / freq:.2f}" for k, v in sorted(z.items(), key=lambda kv: kv[1])[:14]
        )
        out.append(f"  core {p}: {s}")
    wk = sorted(
        (int(r["time[cycles since reset]"]) - t0) / freq
        for r in rs
        if r["zone name"] == "BRISC-KERNEL" and r["type"] == "ZONE_START" and int(r["time[cycles since reset]"]) >= t0
    )
    print(f"=== chip {dev}: BRISC kernel starts min {wk[0]:.2f} med {wk[len(wk)//2]:.2f} max {wk[-1]:.2f}")
    print("\n".join(out))

# FastH3 t767: reduce a device profiler CSV (profile_log_device.csv, DRAM profiler) of a `prof` snapshot run to tables.
# usage: python reduce767.py <out dir of the job> [runs per case; default: runs found / cases]      (CPU only; imports nothing of tt-metal)
# Per kernel run of a RISC: the firmware *-KERNEL zone gives its duration; "T767" data rows (t767_prof.hpp) give
# slot << 56 | count << 32 | cycles. Slots 0..7 / 8..15: iteration start / end, cycles since kernel start.
# A case = REPS + 2 launches (compile, trace capture, replays); the last replay is the one reported.
import csv
import json
import statistics as st
import sys
from collections import defaultdict

READER = {16: "ring sync wait", 17: "Q read", 18: "plan reserve", 19: "mask reads", 20: "plan build (incl mask)",
          21: "stream total", 22: "KV cb reserve", 23: "DRAM fetch", 24: "credit wait", 25: "multicast+flush",
          26: "consumer wait", 27: "chain stream_piece", 28: "pooled", 29: "balance pre-pass", 30: "key bias",
          31: "grant ahead"}  # fmt: skip
COMPUTE = {16: "plan wait", 17: "pop_kv", 18: "step_pieces total", 19: "run_step", 20: "K/Q wait", 21: "S1 QK^T",
           22: "S2 row max", 23: "S2b rescale test", 24: "S3+S4", 25: "S5+S6", 26: "S6b+end", 27: "V wait",
           28: "normalize", 29: "pooled", 31: "piece loops total", 32: "member tables"}  # fmt: skip


def load(path):
    with open(path, newline="") as f:
        head = f.readline()
        freq = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        ix = {c.strip(): i for i, c in enumerate(next(rd))}
        iD, iX, iY, iR = ix["PCIe slot"], ix["core_x"], ix["core_y"], ix["RISC processor type"]
        iT, iV, iZ, iK = ix["time[cycles since reset]"], ix["data"], ix["zone name"], ix["type"]
        ev = defaultdict(list)
        for r in rd:
            z, k = r[iZ].strip(), r[iK].strip()
            if z == "T767":
                kind = "d"
            elif z.endswith("-KERNEL") and k in ("ZONE_START", "ZONE_END"):
                kind = "s" if k == "ZONE_START" else "e"
            else:
                continue
            ev[(int(r[iD]), int(r[iX]), int(r[iY]), r[iR].strip())].append((int(r[iT]), kind, int(r[iV] or 0)))
    runs = {}  # (dev, x, y, risc) -> [{"kern": cycles, "slots": {slot: (count, cycles)}}] with T767 rows, time order
    for key, lst in ev.items():
        lst.sort()
        cur, out = None, []
        for t, kind, val in lst:
            if kind == "s":
                cur = {"t0": t, "slots": {}}
            elif cur is None:
                continue
            elif kind == "e":
                if cur["slots"]:
                    out.append({"kern": t - cur["t0"], "slots": cur["slots"]})
                cur = None
            else:
                cur["slots"][val >> 56] = ((val >> 32) & 0xFFFFFF, val & 0xFFFFFFFF)
        if out:
            runs[key] = out
    return freq, runs


def table(title, names, sel, ms):
    """sel: list of runs (one per core)."""
    print(f"\n{title}: {len(sel)} cores, kernel mean {st.mean(ms(r['kern']) for r in sel):.3f} ms, "
          f"max {max(ms(r['kern']) for r in sel):.3f}")  # fmt: skip
    print(f"  {'slot':<26}{'mean ms':>9}{'median':>9}{'max':>9}{'count':>9}")
    for s, name in names.items():
        v = [ms(r["slots"].get(s, (0, 0))[1]) for r in sel]
        c = [r["slots"].get(s, (0, 0))[0] for r in sel]
        print(f"  {name:<26}{st.mean(v):>9.3f}{st.median(v):>9.3f}{max(v):>9.3f}{st.mean(c):>9.1f}")
    print("  iteration: start mean (min..max) -> end mean (min..max), ms since kernel start")
    for i in range(8):
        a = [ms(r["slots"][i][1]) for r in sel if r["slots"].get(i, (0, 0))[0]]
        b = [ms(r["slots"][8 + i][1]) for r in sel if r["slots"].get(8 + i, (0, 0))[0]]
        if a and b:
            print(f"   {i}: {st.mean(a):7.3f} ({min(a):.3f}..{max(a):.3f}) -> {st.mean(b):7.3f} "
                  f"({min(b):.3f}..{max(b):.3f})  n={len(a)}")  # fmt: skip


def main(out_dir, per_case=0):
    freq, runs = load(f"{out_dir}/profile_log_device.csv")
    ms = lambda cyc: cyc / (freq * 1e3)
    cases = [json.loads(l)["case"] for l in open(f"{out_dir}/prof_order.jsonl") if l.strip()]
    counts = defaultdict(int)
    for (dev, x, y, risc), lst in runs.items():
        counts[(risc, len(lst))] += 1
    per_case = per_case or max(len(lst) for lst in runs.values()) // len(cases)  # launches the profiler kept per case
    print(f"freq {freq} MHz; (risc, runs with marks) -> cores: {dict(counts)}; cases {cases}; per case {per_case}")
    for ci, case in enumerate(cases):
        for risc_pred, names, label in ((lambda r: "TRISC" not in r, READER, "reader"),
                                        (lambda r: "TRISC" in r, COMPUTE, "compute (UNPACK)")):  # fmt: skip
            for rep in (per_case - 1,):
                sel = [lst[ci * per_case + rep] for (d, x, y, r), lst in runs.items()
                       if risc_pred(r) and len(lst) > ci * per_case + rep]  # fmt: skip
                if sel:
                    table(f"== {case} {label} rep {rep}", names, sel, ms)
            if label == "reader":  # device 0 only, to see the ring position effect
                for dev in sorted({k[0] for k in runs}):
                    sel = [lst[ci * per_case + per_case - 1] for (d, x, y, r), lst in runs.items()
                           if d == dev and risc_pred(r) and len(lst) > ci * per_case + per_case - 1]  # fmt: skip
                    if sel and dev in (min(k[0] for k in runs), max(k[0] for k in runs)):
                        e = [ms(r["kern"]) for r in sel]
                        print(f"   device {dev}: reader kernel mean {st.mean(e):.3f} max {max(e):.3f} ms")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)

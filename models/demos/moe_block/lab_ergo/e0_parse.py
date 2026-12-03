# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parse an ops_perf_results CSV of test_e0_chip.py (--slow --profile) into per-stage device times.

python models/demos/moe_block/lab_ergo/e0_parse.py <csv> [--ops] [--deskew]

Groups ops by the test's signposts ("E0 R=.. <variant> <mmcfg> it=N"), drops it=0 (warm-up), sums DEVICE KERNEL
DURATION per stage per iteration, and prints the median over the measured iterations (us). --ops also prints
each op of the last iteration.
"""
import csv
import re
import statistics
import sys
from collections import defaultdict

DUR = "DEVICE KERNEL DURATION [ns]"
SKEW = "DEVICE KERNEL FIRST TO LAST START [ns]"
# USE FAST DISPATCH (11x10) for timing: slow dispatch launches the cores one by one from the host (~7.6 us a core: 120 cores -> ~910 us of FIRST TO LAST
# START), and DEVICE KERNEL DURATION includes that skew. --deskew (unreliable, see E0.md) reports
# DURATION - FIRST TO LAST START, i.e. the time from the last core's start to the op's end (a lower bound of the
# op's work; ~exact for ops whose cores synchronize, e.g. mcast matmuls). --raw keeps the raw duration.
RAW = "--deskew" not in sys.argv  # default: raw DEVICE KERNEL DURATION (correct under fast dispatch)
H, I, N_LOC = 8192, 4096, 8
DRAM_FLOOR_US = N_LOC * 2 * H * I * 0.5625 / 512e9 * 1e6
STAGES = ["up", "relu", "square", "down", "norm", "mul_g", "mul_w", "concat/other", "combine_mm"]


def label(ops):
    """ops: list of (code, attrs, ns) in one iteration -> list of stage labels."""
    labels = []
    mm = [i for i, o in enumerate(ops) if "Matmul" in o[0]]
    muls_between = 0
    for i, (code, attrs, ns) in enumerate(ops):
        a = attrs.upper()
        if "Matmul" in code:
            k = mm.index(i)
            labels.append("combine_mm" if i == mm[-1] else ("up" if k % 2 == 0 else "down"))
        elif "Unary" in code:
            labels.append("relu" if "RELU" in a and "SQUARE" not in a else "square")
        elif "LayerNorm" in code or "RMS" in code.upper() or "Norm" in code:
            labels.append("norm")
            muls_between = 0
        elif "Binary" in code:
            # batched: norm -> mul(g) -> mul(w); loop: norm(weight=g) -> mul(w)
            nxt = ops[i + 1][0] if i + 1 < len(ops) else ""
            labels.append("mul_g" if "Binary" in nxt else "mul_w")
        else:
            labels.append("concat/other")
    return labels


SKEWS = {}


def main(path, show_ops=False):
    groups = defaultdict(list)  # key -> list of iterations (list of ops)
    cur = None
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["OP TYPE"] == "signpost":
                m = re.match(r"E0 R=(\d+) (\S+) (\S+) it=(\d+)", row["OP CODE"])
                mn = re.match(r"E0N R=(\d+) (\S+) it=(\d+)", row["OP CODE"])
                if mn:  # norm test: (R, "norm:"+variant, "-")
                    m = re.match(r"(\d+) (\S+) (\S+) (\d+)", f"{mn.group(1)} norm:{mn.group(2)} - {mn.group(3)}")
                if m:
                    cur = (int(m.group(1)), m.group(2), m.group(3))
                    groups[cur].append([])
                    if m.group(4) == "0":
                        groups[cur].pop()
                        groups[cur].append(None)  # warm-up marker
                else:
                    cur = None
                continue
            if cur is None or not row.get(DUR):
                continue
            if groups[cur][-1] is None:
                continue
            ns = float(row[DUR]) - (0.0 if RAW or not row.get(SKEW) else float(row[SKEW]))
            groups[cur][-1].append((row["OP CODE"], row.get("ATTRIBUTES", ""), ns, row.get("CORE COUNT", "")))
            SKEWS[cur] = max(SKEWS.get(cur, 0.0), float(row.get(SKEW) or 0.0))
    for key in sorted(groups):
        R, var, mmk = key
        its = [it for it in groups[key] if it]
        if not its:
            continue
        skew = SKEWS.get(key, 0.0) / 1e3
        if var.startswith("norm:"):
            per = defaultdict(list)
            for it in its:
                s = defaultdict(float)
                for c, a, ns, _ in it:
                    s[c.replace("DeviceOperation", "")] += ns
                for c, ns in s.items():
                    per[c].append(ns)
            med = {c: statistics.median(v) / 1e3 for c, v in per.items()}
            print(f"R={R} {var:10s} n={len(its)} | " + " ".join(f"{c} {t:.1f}" for c, t in med.items()) +
                  f" | total {sum(med.values()):.1f} us | max first-to-last-start {skew:.1f}")
            if show_ops:
                for c, a, ns, cores in its[-1]:
                    print(f"    {c:40s} cores {cores:>4s} {ns / 1e3:9.1f} us")
            continue
        per = defaultdict(list)
        tot = []
        for it in its:
            labs = label([(c, a, n) for c, a, n, _ in it])
            s = defaultdict(float)
            for lab, (_, _, ns, _) in zip(labs, it):
                s[lab] += ns
            for st in STAGES:
                per[st].append(s.get(st, 0.0))
            tot.append(sum(ns for _, _, ns, _ in it))
        med = {st: statistics.median(v) / 1e3 for st, v in per.items()}
        experts = sum(med[s] for s in ("up", "relu", "square", "down", "norm", "mul_g", "mul_w"))
        norm = med["norm"] + med["mul_g"]
        math_floor = 4 * N_LOC * R * H * I / 663e12 * 1e6
        print(f"R={R} {var:8s} {mmk:5s} n={len(its)} | " + " ".join(f"{s} {med[s]:.1f}" for s in STAGES if med[s]) +
              f" | experts {experts:.1f} (mm {med['up'] + med['down']:.1f}) norm(+g) {norm:.1f} = {100 * norm / experts:.1f}%"
              f" | all {statistics.median(tot) / 1e3:.1f} | floors DRAM {DRAM_FLOOR_US:.0f} math {math_floor:.0f}"
              f" | mm/DRAM floor {(med['up'] + med['down']) / DRAM_FLOOR_US:.2f}x | max first-to-last-start {skew:.1f}")
        if show_ops:
            for c, a, ns, cores in its[-1]:
                print(f"    {c:40s} cores {cores:>4s} {ns / 1e3:9.1f} us")


if __name__ == "__main__":
    main(sys.argv[1], "--ops" in sys.argv)

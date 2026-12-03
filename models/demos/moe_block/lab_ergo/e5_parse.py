# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parse a tracy ops_perf_results CSV of test_e5_deepseek_re.py (fast dispatch --profile).

python models/demos/moe_block/lab_ergo/e5_parse.py [<csv>|latest] [--chip N]

Groups device ops by the signposts "E5 <case> it=<n>", drops it=0 (warm-up), and prints per case: the op, cores,
median / min / max DEVICE KERNEL DURATION (us, summed over the ops of one call), the max FIRST TO LAST START, the DRAM
floor of the call's weight bytes (bf4 0.5625 B, 512 GB/s) and % of floor, us an expert.
"""
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

DUR = "DEVICE KERNEL DURATION [ns]"
SKEW = "DEVICE KERNEL FIRST TO LAST START [ns]"
MODELS = {"dsv3": (7168, 2048), "glm": (6144, 2048), "ergo2k": (8192, 2048), "ergo4k": (8192, 4096)}


def floor_us(model, E):
    H, I = MODELS[model]
    return E * 3 * H * I * 0.5625 / 512e9 * 1e6


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    chip = sys.argv[sys.argv.index("--chip") + 1] if "--chip" in sys.argv else "0"
    path = args[0] if args and args[0] != "latest" and os.path.exists(args[0]) else None
    if path is None:
        root = os.path.join(os.path.dirname(__file__), "../../../../generated", f"profiler-chip{chip}", "reports")
        path = sorted(glob.glob(os.path.join(root, "*", "ops_perf_results*.csv")), key=os.path.getmtime)[-1]
    print(f"# {path}")
    calls = defaultdict(list)  # case -> [ (sum ns, max skew, codes, cores) ]
    cur = None
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["OP TYPE"] == "signpost":
                m = re.match(r"E5 (\S+) it=(\d+)", row["OP CODE"])
                cur = None
                if m and m.group(2) != "0":
                    cur = m.group(1)
                    calls[cur].append([0.0, 0.0, [], []])
                continue
            if cur is None or not row.get(DUR):
                continue
            c = calls[cur][-1]
            c[0] += float(row[DUR])
            c[1] = max(c[1], float(row.get(SKEW) or 0))
            c[2].append(row["OP CODE"])
            c[3].append(row.get("CORE COUNT", ""))
    print("| case | ops | cores | n | median us | min | max | f2l start us | floor us | % floor | us/expert |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for case, cs in calls.items():
        op, model, E, R, place = case.split("-")[:5]
        d = [c[0] / 1e3 for c in cs]
        med = statistics.median(d)
        fl = floor_us(model, int(E))
        print(
            f"| {case} | {'+'.join(sorted(set(sum((c[2] for c in cs), []))))} | {'/'.join(sorted(set(cs[0][3])))} "
            f"| {len(d)} | {med:.1f} | {min(d):.1f} | {max(d):.1f} | {max(c[1] for c in cs) / 1e3:.2f} | {fl:.0f} "
            f"| {100 * fl / med:.0f}% | {med / int(E):.1f} |"
        )


if __name__ == "__main__":
    main()
